"""Record-level RDP accounting for the bayesian-lora ladder.

Legacy (E0) epsilon reuses ``ai_client.fl_client._compute_cumulative_epsilon``
per silo (the accountant the base client reports) and averages over silos.
Poisson DP-SGD uses Opacus's subsampled-Gaussian
RDP curve on the same ``RDPAccountant.DEFAULT_ALPHAS`` grid that
``ai_client.fl_client._compute_cumulative_epsilon`` uses, plus an optional
one-shot Gaussian release of L2-clipped label counts (sensitivity ``clip``,
std ``sigma_counts * clip``) whose RDP ``alpha / (2 sigma_counts^2)`` adds
across mechanisms.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from opacus.accountants import RDPAccountant
from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent

from ai_client.fl_client import _compute_cumulative_epsilon

ALPHAS: list[float] = list(RDPAccountant.DEFAULT_ALPHAS)

HERALD_SILOS: tuple[tuple[int, int], ...] = (
    (155, 1550),
    (150, 1508),
    (151, 1518),
    (152, 1527),
    (149, 1492),
)
LEGACY_SIGMA = 0.4508
LEGACY_ROUNDS = 20
THREE_WAY_TRAIN_FRACTION = 0.875


def legacy_epsilon(
    sigma: float = LEGACY_SIGMA,
    rounds: int = LEGACY_ROUNDS,
    silos: tuple[tuple[int, int], ...] = HERALD_SILOS,
    delta: float = 1e-5,
) -> float:
    per_silo = [
        _compute_cumulative_epsilon(sigma, k / n, k * rounds, delta) for k, n in silos
    ]
    return float(np.mean(per_silo))


def steps_per_round(n: int, batch_size: int, epochs_per_round: float) -> int:
    return max(1, round(epochs_per_round * n / batch_size))


def sample_rate(n: int, batch_size: int) -> float:
    return min(1.0, batch_size / n)


def poisson_rdp(
    q: float, sigma: float, steps: int, alphas: Sequence[float] = ALPHAS
) -> np.ndarray:
    if steps <= 0:
        return np.zeros(len(alphas))
    return np.asarray(
        compute_rdp(q=q, noise_multiplier=sigma, steps=steps, orders=alphas)
    )


def gaussian_release_rdp(
    sigma_counts: float, releases: int = 1, alphas: Sequence[float] = ALPHAS
) -> np.ndarray:
    if releases <= 0:
        return np.zeros(len(alphas))
    if sigma_counts <= 0:
        return np.full(len(alphas), np.inf)
    return releases * np.asarray(alphas) / (2.0 * sigma_counts**2)


def epsilon_from_rdp(
    rdp: np.ndarray, delta: float, alphas: Sequence[float] = ALPHAS
) -> float:
    eps, _ = get_privacy_spent(orders=list(alphas), rdp=rdp, delta=delta)
    return float(eps)


def poisson_epsilon(
    n: int,
    batch_size: int,
    sigma: float,
    rounds: int,
    epochs_per_round: float = 1.0,
    delta: float = 1e-5,
    sigma_counts: float | None = None,
) -> float:
    if sigma <= 0:
        return float("inf")
    q = sample_rate(n, batch_size)
    steps = steps_per_round(n, batch_size, epochs_per_round) * rounds
    rdp = poisson_rdp(q, sigma, steps)
    if sigma_counts is not None:
        rdp = rdp + gaussian_release_rdp(sigma_counts)
    return epsilon_from_rdp(rdp, delta)


def silo_mean_poisson_epsilon(
    silo_sizes: Sequence[int],
    batch_size: int,
    sigma: float,
    rounds: int,
    epochs_per_round: float = 1.0,
    delta: float = 1e-5,
    sigma_counts: float | None = None,
) -> float:
    eps = [
        poisson_epsilon(
            n, batch_size, sigma, rounds, epochs_per_round, delta, sigma_counts
        )
        for n in silo_sizes
    ]
    return float(np.mean(eps))


def nominal_three_way_sizes(
    silos: tuple[tuple[int, int], ...] = HERALD_SILOS,
) -> list[int]:
    return [round(n * THREE_WAY_TRAIN_FRACTION) for _k, n in silos]


def calibrate_sigma(
    target_epsilon: float,
    silo_sizes: Sequence[int],
    batch_size: int,
    rounds: int,
    epochs_per_round: float = 1.0,
    delta: float = 1e-5,
    sigma_counts: float | None = None,
    lo: float = 0.05,
    hi: float = 100.0,
    tol: float = 1e-9,
) -> float:
    def f(s: float) -> float:
        return silo_mean_poisson_epsilon(
            silo_sizes, batch_size, s, rounds, epochs_per_round, delta, sigma_counts
        )

    if f(hi) > target_epsilon:
        raise ValueError(
            f"target epsilon {target_epsilon} unreachable even at sigma={hi} "
            "(counts channel alone may exceed it)"
        )
    if f(lo) <= target_epsilon:
        return lo
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if f(mid) > target_epsilon:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return hi


@dataclass
class PoissonAccountant:
    noise_multiplier: float
    sample_rate: float
    delta: float = 1e-5
    total_steps: int = 0
    counts_releases: list[float] = field(default_factory=list)

    def step(self, steps: int) -> None:
        if steps < 0:
            raise ValueError("steps must be >= 0")
        self.total_steps += steps

    def record_counts_release(self, sigma_counts: float) -> None:
        self.counts_releases.append(float(sigma_counts))

    def rdp(self) -> np.ndarray:
        rdp = poisson_rdp(self.sample_rate, self.noise_multiplier, self.total_steps)
        for s in self.counts_releases:
            rdp = rdp + gaussian_release_rdp(s)
        return rdp

    def get_epsilon(self) -> float:
        if self.total_steps == 0 and not self.counts_releases:
            return 0.0
        if self.noise_multiplier <= 0 and self.total_steps > 0:
            return float("inf")
        return epsilon_from_rdp(self.rdp(), self.delta)
