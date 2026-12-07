"""Tests for privacy_cost.accountant.epsilon().

  (i)   epsilon() agrees with tolerance-bounded expectations (sanity checks).
  (ii)  monotonicity: higher sigma -> lower (or equal) epsilon for fixed
        (q/silos, R, delta).
  (iii) regression test reproducing HERALD's known cumulative epsilons
        (305.92 / 55.70 / 17.37 for sigma 0.5/1.0/2.0, R=20, delta=1e-5).
"""

from __future__ import annotations

import pytest
from privacy_cost.accountant import MethodConfig, epsilon

# The 5 (k, n) = (optimizer steps/round, local train-set size) silo pairs
# of HERALD's FedProx DP-SGD sweep (same table as
# experiments/adaptive-clipping/analysis/renyi_group_composition.py).
HERALD_SILOS = ((155, 1550), (150, 1508), (151, 1518), (152, 1527), (149, 1492))

# Final-round epsilon_cumulative logged by those runs (identical across seeds).
KNOWN_HERALD_EPSILON = {0.5: 305.9235, 1.0: 55.7041, 2.0: 17.3668}


def _record_level_config(sigma: float) -> MethodConfig:
    return MethodConfig(
        method="fedprox_dpsgd_record_level",
        sigma=sigma,
        rounds=20,
        delta=1e-5,
        silos=HERALD_SILOS,
        accountant="rdp",
    )


def _client_level_config(sigma: float) -> MethodConfig:
    return MethodConfig(
        method="client_level_dp",
        sigma=sigma,
        rounds=20,
        delta=1e-5,
        accountant="client_level",
    )


def _per_layer_config(sigma: float, n_groups: int = 13) -> MethodConfig:
    return MethodConfig(
        method="per_layer_adaptive_clipping",
        sigma=sigma,
        rounds=20,
        delta=1e-5,
        sample_rate=0.1,
        steps_per_round=150,
        n_groups=n_groups,
        accountant="rdp_group_composed",
    )


class TestBasicBehaviour:
    def test_zero_sigma_returns_inf_for_rdp(self):
        assert epsilon(_record_level_config(0.0)) == float("inf")

    def test_zero_sigma_returns_inf_for_client_level(self):
        assert epsilon(_client_level_config(0.0)) == float("inf")

    def test_zero_sigma_returns_inf_for_group_composed(self):
        assert epsilon(_per_layer_config(0.0)) == float("inf")

    def test_group_composed_with_n_groups_1_matches_plain_opacus(self):
        # n_groups=1 must reduce exactly to Opacus's own single-mechanism
        # RDP curve on the same alpha grid. This mirrors
        # experiments/adaptive-clipping/tests/test_renyi_group_composition.py
        # ::test_g1_matches_plain_opacus_accounting exactly, so it must
        # keep agreeing after the move to adaptive_clipping.accounting.
        from adaptive_clipping.accounting import DEFAULT_ALPHAS
        from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent

        cfg = _per_layer_config(sigma=1.0, n_groups=1)
        eps_group = epsilon(cfg)

        total_steps = cfg.steps_per_round * cfg.rounds
        rdp = compute_rdp(
            q=cfg.sample_rate,
            noise_multiplier=cfg.sigma,
            steps=total_steps,
            orders=DEFAULT_ALPHAS,
        )
        eps_plain, _alpha = get_privacy_spent(
            orders=DEFAULT_ALPHAS, rdp=rdp, delta=cfg.delta
        )
        assert eps_group == eps_plain

    def test_group_composed_increases_with_n_groups(self):
        # More independent noised releases per step -> more privacy spent,
        # for identical (q, sigma, steps, delta).
        eps_g1 = epsilon(_per_layer_config(sigma=1.0, n_groups=1))
        eps_g13 = epsilon(_per_layer_config(sigma=1.0, n_groups=13))
        assert eps_g13 > eps_g1

    def test_group_composed_without_rate_and_steps_raises(self):
        cfg = MethodConfig(
            method="x", sigma=1.0, rounds=20, accountant="rdp_group_composed"
        )
        with pytest.raises(ValueError):
            epsilon(cfg)

    def test_unknown_accountant_raises(self):
        cfg = MethodConfig(method="x", sigma=1.0, rounds=20, accountant="bogus")
        with pytest.raises(ValueError):
            epsilon(cfg)

    def test_rdp_without_silos_or_rate_raises(self):
        cfg = MethodConfig(method="x", sigma=1.0, rounds=20)
        with pytest.raises(ValueError):
            epsilon(cfg)

    def test_rdp_with_explicit_sample_rate_and_steps(self):
        cfg = MethodConfig(
            method="explicit",
            sigma=1.0,
            rounds=20,
            sample_rate=0.1,
            steps_per_round=150,
        )
        eps = epsilon(cfg)
        assert eps > 0 and eps < float("inf")


class TestMonotonicity:
    def test_monotonic_in_sigma_record_level(self):
        eps_low_sigma = epsilon(_record_level_config(0.5))
        eps_mid_sigma = epsilon(_record_level_config(1.0))
        eps_high_sigma = epsilon(_record_level_config(2.0))
        assert eps_low_sigma > eps_mid_sigma > eps_high_sigma, (
            "critical invariant: higher noise multiplier must spend less "
            "epsilon for identical (q, R, delta)"
        )

    def test_monotonic_in_sigma_client_level(self):
        eps_low_sigma = epsilon(_client_level_config(0.5))
        eps_mid_sigma = epsilon(_client_level_config(1.0))
        eps_high_sigma = epsilon(_client_level_config(2.0))
        assert eps_low_sigma > eps_mid_sigma > eps_high_sigma

    def test_monotonic_in_sigma_group_composed(self):
        eps_low_sigma = epsilon(_per_layer_config(0.5))
        eps_mid_sigma = epsilon(_per_layer_config(1.0))
        eps_high_sigma = epsilon(_per_layer_config(2.0))
        assert eps_low_sigma > eps_mid_sigma > eps_high_sigma


class TestReproducesKnownHeraldEpsilons:
    @pytest.mark.parametrize("sigma", [0.5, 1.0, 2.0])
    def test_reproduces_known_herald_epsilons(self, sigma):
        got = epsilon(_record_level_config(sigma))
        target = KNOWN_HERALD_EPSILON[sigma]
        rel_error = abs(got - target) / target
        assert rel_error < 0.001, (
            f"sigma={sigma}: got eps={got:.4f}, HERALD logged {target} "
            f"(rel_error={rel_error:.4%}) -- accountant call or silo table "
            "has drifted from the logged experiment"
        )
