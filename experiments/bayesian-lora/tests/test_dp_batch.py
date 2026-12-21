from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from bayesian_lora.dp_batch import DPBatchPrivatizer, poisson_sample_indices
from bayesian_lora.training import BLoRATrainConfig, run_local_round, wire_parameters
from ivon import IVON


def _param(*shape: int) -> torch.nn.Parameter:
    return torch.nn.Parameter(torch.zeros(*shape))


def _total_norm(params) -> float:
    return math.sqrt(sum(float(p.grad.pow(2).sum()) for p in params))


class TestPoissonSampling:
    def test_empirical_rate_matches_q(self):
        n, q = 200_000, 0.05
        g = torch.Generator().manual_seed(0)
        k = poisson_sample_indices(n, q, g).numel()
        assert abs(k / n - q) < 4 * math.sqrt(q * (1 - q) / n)

    def test_batch_size_is_random_not_fixed(self):
        g = torch.Generator().manual_seed(1)
        sizes = {poisson_sample_indices(1000, 64 / 1000, g).numel() for _ in range(50)}
        assert len(sizes) > 5
        assert abs(np.mean(list(sizes)) - 64) < 10

    @pytest.mark.parametrize("q", [0.0, -0.1, 1.5])
    def test_rejects_invalid_rate(self, q):
        with pytest.raises(ValueError):
            poisson_sample_indices(10, q)


class TestPerSampleClipping:
    def test_large_gradient_clipped_to_C(self):
        a, b = _param(10), _param(3, 4)
        priv = DPBatchPrivatizer(
            [a, b], max_grad_norm=1.0, noise_multiplier=0.0, expected_batch_size=1
        )
        a.grad = torch.full((10,), 50.0)
        b.grad = torch.full((3, 4), -20.0)
        assert priv.accumulate_sample() > 1.0
        priv.finalize()
        assert _total_norm([a, b]) <= 1.0 * (1 + 1e-6)

    def test_small_gradient_untouched(self):
        a = _param(5)
        priv = DPBatchPrivatizer(
            [a], max_grad_norm=1.0, noise_multiplier=0.0, expected_batch_size=1
        )
        g = torch.tensor([0.1, -0.2, 0.05, 0.0, 0.3])
        a.grad = g.clone()
        priv.accumulate_sample()
        priv.finalize()
        assert torch.allclose(a.grad, g)

    def test_each_real_microsample_contribution_le_C(self, tiny_model, tiny_dataset):
        params = [p for _, p in wire_parameters(tiny_model)]
        c = 1e-3
        priv = DPBatchPrivatizer(
            params, max_grad_norm=c, noise_multiplier=0.0, expected_batch_size=1
        )
        prev = [s.clone() for s in priv._sum]
        for i in range(8):
            item = tiny_dataset[i]
            out = tiny_model(
                input_ids=item["input_ids"][None],
                attention_mask=item["attention_mask"][None],
                labels=item["labels"][None],
            )
            out["loss"].backward()
            raw = priv.accumulate_sample()
            assert raw > c
            delta = math.sqrt(
                sum(float((s - p).pow(2).sum()) for s, p in zip(priv._sum, prev))
            )
            assert delta <= c * (1 + 1e-5)
            assert all(p.grad is None for p in params)
            prev = [s.clone() for s in priv._sum]


class TestNoise:
    def test_noise_std_is_sigma_C_over_B(self):
        a = _param(200_000)
        sigma, c, b = 2.0, 0.5, 4.0
        priv = DPBatchPrivatizer(
            [a], c, sigma, b, generator=torch.Generator().manual_seed(0)
        )
        priv.finalize()
        assert abs(float(a.grad.std()) - sigma * c / b) / (sigma * c / b) < 0.01
        assert abs(float(a.grad.mean())) < 1e-2

    def test_noise_drawn_once_per_logical_batch(
        self, tiny_model, tiny_dataset, monkeypatch
    ):
        calls = {"n": 0}
        real_normal = torch.normal

        def counting_normal(*args, **kwargs):
            calls["n"] += 1
            return real_normal(*args, **kwargs)

        monkeypatch.setattr(torch, "normal", counting_normal)
        cfg = BLoRATrainConfig(
            optimizer="adamw", batch_size=8, noise_multiplier=1.0, epochs_per_round=1.0
        )
        result = run_local_round(
            tiny_model,
            tiny_dataset,
            cfg,
            sampling_generator=torch.Generator().manual_seed(0),
        )
        n_tensors = len(wire_parameters(tiny_model))
        assert result.steps == 4
        assert result.metrics["dp_noise_draws"] == result.steps
        assert calls["n"] == result.steps * n_tensors

    def test_empty_batch_still_noised_and_normalised_by_expected_B(self):
        a = _param(1000)
        priv = DPBatchPrivatizer(
            [a],
            1.0,
            1.0,
            expected_batch_size=10.0,
            generator=torch.Generator().manual_seed(0),
        )
        priv.finalize()
        assert priv.noise_draws == 1
        assert 0.08 < float(a.grad.std()) < 0.12

    def test_no_noise_when_sigma_zero(self):
        a = _param(4)
        priv = DPBatchPrivatizer([a], 1.0, 0.0, expected_batch_size=2.0)
        a.grad = torch.ones(4) * 0.1
        priv.accumulate_sample()
        priv.finalize()
        assert torch.allclose(a.grad, torch.ones(4) * 0.05)


class TestDataIndependentTermsAfterNoise:
    def test_prox_added_after_clip_and_not_clipped(self):
        a = torch.nn.Parameter(torch.full((4,), 50.0))
        ref = torch.zeros(4)
        mu, c = 0.5, 1.0
        priv = DPBatchPrivatizer([a], c, 0.0, expected_batch_size=1)
        g = torch.full((4,), 10.0)
        a.grad = g.clone()
        priv.accumulate_sample()
        priv.finalize([ref], proximal_mu=mu)
        clipped = g * (c / float(g.norm()))
        expected = clipped + mu * (a.detach() - ref)
        assert torch.allclose(a.grad, expected)
        assert float(a.grad.norm()) > 10 * c

    def test_ivon_avg_grad_is_privatized_gradient(self, tiny_model, tiny_dataset):
        params = [p for _, p in wire_parameters(tiny_model)]
        c, b = 1e-3, 4.0
        opt = IVON(params, lr=0.01, ess=32.0, hess_init=1.0, weight_decay=10.0)
        priv = DPBatchPrivatizer(params, c, 0.0, expected_batch_size=b)
        with opt.sampled_params(train=True):
            for i in range(3):
                item = tiny_dataset[i]
                tiny_model(
                    input_ids=item["input_ids"][None],
                    attention_mask=item["attention_mask"][None],
                    labels=item["labels"][None],
                )["loss"].backward()
                priv.accumulate_sample()
            priv.finalize()
            privatized = torch.cat([p.grad.flatten() for p in params]).clone()
        avg_grad = opt.state["avg_grad"]
        assert torch.allclose(avg_grad, privatized)
        assert float(avg_grad.norm()) <= 3 * c / b * (1 + 1e-5)
