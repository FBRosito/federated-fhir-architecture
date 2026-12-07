"""Corrected per-layer epsilon accounting for G independent per-group Gaussian
releases sharing the same subsampled batch each step.

Renyi divergence adds across independent mechanisms: RDP_total(alpha) =
G * RDP_single(alpha), where RDP_single is Opacus's own subsampled-Gaussian
RDP curve (opacus.accountants.analysis.rdp.compute_rdp) at the REAL sigma --
not a substitution of sigma -> sigma/sqrt(G) into compute_rdp's sigma
argument. That substitution is only exact for the non-subsampled Gaussian
mechanism (RDP = alpha/(2*sigma^2)); Opacus's subsampled RDP is a
non-linear function of (q, sigma) jointly, so substituting sigma_eff does
not correctly propagate the G-fold composition through the subsampling
term. Verified numerically: substituting sigma_eff gives ~4x the value
produced by multiplying the RDP curve directly.

Moved here (from analysis/renyi_group_composition.py) so it is importable
as a proper library call from outside this experiment -- notably by
privacy_cost's equalization operator E. analysis/renyi_group_composition.py
re-exports this module's symbols unchanged for its own CLI (`main()`).
"""

from __future__ import annotations

from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent

DEFAULT_ALPHAS = (
    [1 + x / 100.0 for x in range(1, 100)] + list(range(2, 64)) + [128, 256, 512, 1024]
)


def group_composed_epsilon(
    q: float,
    noise_multiplier: float,
    steps: int,
    delta: float,
    n_groups: int = 1,
    alphas: list[float] | None = None,
) -> tuple[float, float]:
    """Corrected (epsilon, best_alpha) for n_groups independent Gaussian
    releases per step, each with the same (q, noise_multiplier, steps).

    n_groups=1 reduces exactly to Opacus's own single-mechanism accounting
    (sanity-checked in tests/test_renyi_group_composition.py and
    experiments/privacy-cost/tests/test_accountant.py).
    """
    orders = alphas if alphas is not None else DEFAULT_ALPHAS
    rdp_single = compute_rdp(
        q=q, noise_multiplier=noise_multiplier, steps=steps, orders=orders
    )
    rdp_total = [n_groups * r for r in rdp_single]
    eps, alpha = get_privacy_spent(orders=orders, rdp=rdp_total, delta=delta)
    return eps, alpha
