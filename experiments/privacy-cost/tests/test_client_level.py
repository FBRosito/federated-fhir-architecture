from __future__ import annotations

import pytest
from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent
from privacy_cost.accountant import CLIENT_LEVEL_ALPHAS, client_level_epsilon


@pytest.mark.parametrize("sigma", [0.5, 1.0, 2.0, 4.0])
@pytest.mark.parametrize("rounds", [1, 20])
def test_matches_opacus_non_subsampled_gaussian(sigma, rounds):
    rdp = compute_rdp(
        q=1.0, noise_multiplier=sigma, steps=rounds, orders=CLIENT_LEVEL_ALPHAS
    )
    ref, ref_alpha = get_privacy_spent(orders=CLIENT_LEVEL_ALPHAS, rdp=rdp, delta=1e-5)
    eps, alpha = client_level_epsilon(sigma, rounds, 1e-5)
    assert eps == pytest.approx(ref, rel=1e-9)
    assert alpha == ref_alpha


def test_zero_sigma_is_infinite():
    eps, _ = client_level_epsilon(0.0, 20, 1e-5)
    assert eps == float("inf")


def test_monotone_in_rounds_and_sigma():
    assert (
        client_level_epsilon(1.0, 40, 1e-5)[0] > client_level_epsilon(1.0, 20, 1e-5)[0]
    )
    assert (
        client_level_epsilon(2.0, 20, 1e-5)[0] < client_level_epsilon(1.0, 20, 1e-5)[0]
    )
