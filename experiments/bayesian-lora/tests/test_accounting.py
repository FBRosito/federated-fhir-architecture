from __future__ import annotations

import numpy as np
import pytest
from bayesian_lora.accounting import (
    ALPHAS,
    HERALD_SILOS,
    PoissonAccountant,
    calibrate_sigma,
    epsilon_from_rdp,
    gaussian_release_rdp,
    legacy_epsilon,
    nominal_three_way_sizes,
    poisson_epsilon,
    poisson_rdp,
    sample_rate,
    silo_mean_poisson_epsilon,
    steps_per_round,
)
from opacus.accountants.analysis.rdp import compute_rdp

from ai_client.fl_client import _compute_cumulative_epsilon

# silo-mean cumulative epsilon of the legacy sigma=0.4508 baseline (20 rounds, delta=1e-5)
LEGACY_E0_EPSILON = 412.22


class TestLegacyE0:
    def test_reproduces_baseline_epsilon(self):
        assert legacy_epsilon() == pytest.approx(LEGACY_E0_EPSILON, rel=1e-4)

    def test_is_silo_mean_of_base_client_accountant(self):
        per_silo = [
            _compute_cumulative_epsilon(0.4508, k / n, k * 20, 1e-5)
            for k, n in HERALD_SILOS
        ]
        assert legacy_epsilon() == pytest.approx(float(np.mean(per_silo)), rel=1e-12)

    def test_single_rate_approximation_is_410_9(self):
        eps = _compute_cumulative_epsilon(0.4508, 0.1, 150 * 20, 1e-5)
        assert eps == pytest.approx(410.92, abs=0.01)
        assert epsilon_from_rdp(poisson_rdp(0.1, 0.4508, 3000), 1e-5) == pytest.approx(
            eps, rel=1e-12
        )


class TestPoissonDPSGD:
    @pytest.mark.parametrize("batch", [64, 128])
    @pytest.mark.parametrize("sigma", [1.0, 2.0])
    def test_matches_opacus_rdp_accountant(self, batch, sigma):
        n, rounds = 1356, 20
        q, t = sample_rate(n, batch), steps_per_round(n, batch, 1.0)
        ours = poisson_epsilon(n, batch, sigma, rounds)
        via_opacus = _compute_cumulative_epsilon(sigma, q, t * rounds, 1e-5)
        assert ours == pytest.approx(via_opacus, rel=1e-12)

    def test_rdp_curve_is_opacus_compute_rdp(self):
        got = poisson_rdp(0.05, 1.3, 400)
        ref = np.asarray(
            compute_rdp(q=0.05, noise_multiplier=1.3, steps=400, orders=ALPHAS)
        )
        assert np.array_equal(got, ref)

    @pytest.mark.parametrize(("sigma", "expected"), [(1.0, 6.70), (2.0, 2.22)])
    def test_known_values_b64_n1500(self, sigma, expected):
        assert poisson_epsilon(1500, 64, sigma, 20) == pytest.approx(expected, abs=0.01)

    def test_steps_and_rate(self):
        assert steps_per_round(1356, 64, 1.0) == 21
        assert steps_per_round(10, 64, 1.0) == 1
        assert sample_rate(1356, 64) == pytest.approx(64 / 1356)
        assert sample_rate(10, 64) == 1.0

    def test_monotone_in_sigma(self):
        eps = [poisson_epsilon(1356, 64, s, 20) for s in (0.5, 1.0, 2.0, 4.0)]
        assert eps == sorted(eps, reverse=True)


class TestCountsChannel:
    def test_gaussian_release_rdp_formula(self):
        rdp = gaussian_release_rdp(10.0)
        assert np.allclose(rdp, np.asarray(ALPHAS) / 200.0)

    def test_composes_additively(self):
        n, b, s, r, sc = 1356, 64, 2.0, 20, 10.0
        q, t = sample_rate(n, b), steps_per_round(n, b, 1.0)
        expected = epsilon_from_rdp(
            poisson_rdp(q, s, t * r) + np.asarray(ALPHAS) / (2 * sc**2), 1e-5
        )
        got = poisson_epsilon(n, b, s, r, sigma_counts=sc)
        assert got == pytest.approx(expected, rel=1e-12)
        assert got > poisson_epsilon(n, b, s, r)


class TestCalibration:
    @pytest.mark.parametrize("target", [2.4214, 6.7, LEGACY_E0_EPSILON])
    @pytest.mark.parametrize("batch", [64, 128])
    def test_hits_target(self, target, batch):
        sizes = nominal_three_way_sizes()
        sigma = calibrate_sigma(target, sizes, batch, 20)
        assert silo_mean_poisson_epsilon(sizes, batch, sigma, 20) == pytest.approx(
            target, rel=1e-4
        )

    def test_counts_channel_requires_more_sgd_noise(self):
        sizes = nominal_three_way_sizes()
        assert calibrate_sigma(
            2.4214, sizes, 64, 20, sigma_counts=10.0
        ) > calibrate_sigma(2.4214, sizes, 64, 20)

    def test_unreachable_target_raises(self):
        with pytest.raises(ValueError):
            calibrate_sigma(0.01, nominal_three_way_sizes(), 64, 20, sigma_counts=0.5)


class TestPoissonAccountant:
    def test_cumulative_matches_closed_form(self):
        n, b, s = 1356, 64, 1.5
        acc = PoissonAccountant(noise_multiplier=s, sample_rate=sample_rate(n, b))
        for _ in range(20):
            acc.step(steps_per_round(n, b, 1.0))
        assert acc.get_epsilon() == pytest.approx(
            poisson_epsilon(n, b, s, 20), rel=1e-12
        )

    def test_counts_release_included(self):
        n, b, s = 1356, 64, 1.5
        acc = PoissonAccountant(noise_multiplier=s, sample_rate=sample_rate(n, b))
        acc.step(steps_per_round(n, b, 1.0) * 20)
        acc.record_counts_release(10.0)
        assert acc.get_epsilon() == pytest.approx(
            poisson_epsilon(n, b, s, 20, sigma_counts=10.0), rel=1e-12
        )

    def test_zero_noise_is_infinite(self):
        acc = PoissonAccountant(noise_multiplier=0.0, sample_rate=0.05)
        acc.step(1)
        assert acc.get_epsilon() == float("inf")
