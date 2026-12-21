"""Privacy-cost accounting for the equalization operator E.

``epsilon(config)`` is a pure function of (sigma, sample_rate/silos, rounds,
delta) -> eps, computed via RDP without running any training:

  - ``ai_client.fl_client._compute_cumulative_epsilon`` (record-level RDP,
    Opacus ``RDPAccountant``) for methods that clip+noise per optimizer step
    (DP-FedAvg, DP-FedProx).
  - ``client_level_epsilon`` (client-level RDP, one Gaussian release per FL
    round on the aggregate) for client-level DP.
  - ``adaptive_clipping.accounting.group_composed_epsilon`` (record-level
    RDP, G independent per-group Gaussian releases per step) for per-layer
    adaptive clipping, where each attention-layer group gets its own
    clip+noise release per step.

The record-level and per-layer accountants are the ones the training code
itself reports with, so equalized epsilons never drift from logged ones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from adaptive_clipping.accounting import group_composed_epsilon

from ai_client.fl_client import _compute_cumulative_epsilon

CLIENT_LEVEL_ALPHAS: list[float] = (
    [1.0 + x / 1000.0 for x in range(1, 100)]
    + [1.1 + x / 100.0 for x in range(0, 190)]
    + list(range(3, 64))
    + [128.0, 256.0, 512.0, 1024.0, 2048.0]
)


def _rdp_to_dp(rdp_by_alpha: dict[float, float], delta: float) -> tuple[float, float]:
    # Same conversion as opacus.accountants.analysis.rdp.get_privacy_spent
    # (Balle et al., AISTATS 2020, Theorem 21).
    best_eps, best_alpha = float("inf"), float("nan")
    log_delta = math.log(delta)
    for alpha, rdp in rdp_by_alpha.items():
        eps = (
            rdp
            - (log_delta + math.log(alpha)) / (alpha - 1.0)
            + math.log((alpha - 1.0) / alpha)
        )
        if eps < best_eps:
            best_eps, best_alpha = eps, alpha
    return best_eps, best_alpha


def client_level_epsilon(
    sigma: float,
    total_rounds: int,
    delta: float,
    alphas: list[float] | None = None,
) -> tuple[float, float]:
    """(epsilon, best_alpha) for ``total_rounds`` non-subsampled Gaussian
    releases (sensitivity 1, noise multiplier ``sigma``): RDP = alpha / (2 sigma^2)
    per round."""
    if sigma <= 0:
        return float("inf"), float("nan")
    orders = alphas if alphas is not None else CLIENT_LEVEL_ALPHAS
    rdp = {a: total_rounds * a / (2.0 * sigma * sigma) for a in orders}
    return _rdp_to_dp(rdp, delta)


Accountant = Literal["rdp", "client_level", "rdp_group_composed"]


@dataclass(frozen=True)
class MethodConfig:
    """A reparameterizable DP training configuration for one FL method.

    Record-level methods (accountant="rdp") are accounted either as a single
    (sample_rate, steps_per_round) pair, or, when ``silos`` is given, as the
    mean of per-silo RDP accounting over ``silos`` -- (k, n) optimizer-steps
    and local-dataset-size pairs for each silo. HERALD's FedProx DP-SGD
    pipeline reports epsilon_cumulative as this per-silo mean (see
    tests/test_accountant.py::test_reproduces_known_herald_epsilons).

    Client-level methods (accountant="client_level") noise the aggregate
    once per round; ``sigma`` and ``rounds`` are the only accounting inputs
    (clipping norm C0/C_silo affects sensitivity/utility, not epsilon).

    Per-layer methods (accountant="rdp_group_composed") behave like the
    record-level "rdp" accountant (same ``sample_rate``/``steps_per_round``
    or ``silos`` inputs) but additionally noise ``n_groups`` independent
    per-attention-layer groups each step; RDP adds across the groups
    (see adaptive_clipping.accounting for the derivation).
    """

    method: str
    sigma: float
    rounds: int
    delta: float = 1e-5
    sample_rate: float | None = None
    steps_per_round: int | None = None
    silos: tuple[tuple[int, int], ...] | None = None
    n_groups: int = 1
    accountant: Accountant = "rdp"


def epsilon(config: MethodConfig) -> float:
    """Privacy cost of ``config``, without running any training."""
    if config.accountant == "client_level":
        eps, _alpha = client_level_epsilon(config.sigma, config.rounds, config.delta)
        return eps

    if config.accountant not in ("rdp", "rdp_group_composed"):
        raise ValueError(f"unknown accountant {config.accountant!r}")

    if config.accountant == "rdp_group_composed":
        if config.sample_rate is None or config.steps_per_round is None:
            raise ValueError(
                "rdp_group_composed accountant needs both `sample_rate` and "
                "`steps_per_round` (silos are not supported for this "
                "accountant -- pass per-silo mean q/steps explicitly if "
                "needed)"
            )
        total_steps = config.steps_per_round * config.rounds
        eps, _alpha = group_composed_epsilon(
            config.sample_rate,
            config.sigma,
            total_steps,
            config.delta,
            n_groups=config.n_groups,
        )
        return eps

    if config.silos is not None:
        per_silo = [
            _compute_cumulative_epsilon(
                config.sigma, k / n, k * config.rounds, config.delta
            )
            for k, n in config.silos
        ]
        return sum(per_silo) / len(per_silo)

    if config.sample_rate is None or config.steps_per_round is None:
        raise ValueError(
            "rdp accountant needs either `silos` or both `sample_rate` and "
            "`steps_per_round`"
        )
    total_steps = config.steps_per_round * config.rounds
    return _compute_cumulative_epsilon(
        config.sigma, config.sample_rate, total_steps, config.delta
    )
