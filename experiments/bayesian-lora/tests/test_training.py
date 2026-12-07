from __future__ import annotations

import numpy as np
import pytest
import torch
from bayesian_lora.payload import Payload
from bayesian_lora.priors import (
    apply_bias_prior,
    log_odds_bias,
    noisy_label_counts,
    prevalence_from_counts,
)
from bayesian_lora.training import BLoRATrainConfig, run_local_round, wire_parameters
from tests.conftest import NUM_LABELS

from ai_client.model_setup_bert import get_bert_parameters


def test_wire_order_matches_get_bert_parameters(tiny_model):
    wire = [p.detach().numpy() for _, p in wire_parameters(tiny_model)]
    ref = get_bert_parameters(tiny_model)
    assert len(wire) == len(ref)
    for a, b in zip(wire, ref):
        np.testing.assert_array_equal(a, b)


def test_frozen_lora_a_rejected(tiny_model):
    for name, p in tiny_model.encoder.named_parameters():
        if "lora_A" in name:
            p.requires_grad = False
    with pytest.raises(ValueError):
        wire_parameters(tiny_model)


@pytest.mark.parametrize("optimizer", ["adamw", "ivon"])
def test_round_produces_valid_payload(tiny_model, tiny_dataset, optimizer):
    before = [a.copy() for a in get_bert_parameters(tiny_model)]
    cfg = BLoRATrainConfig(
        optimizer=optimizer, batch_size=8, noise_multiplier=1.0, ivon_lr=0.01
    )
    result = run_local_round(
        tiny_model,
        tiny_dataset,
        cfg,
        sampling_generator=torch.Generator().manual_seed(0),
    )
    payload = Payload(
        result.means, result.precisions, np.zeros(NUM_LABELS, dtype=np.float32)
    )
    assert payload.n_lora == 8
    assert result.steps == 4 and result.sample_rate == pytest.approx(8 / 32)
    assert result.metrics["dp_noise_draws"] == 4
    assert any(not np.allclose(a, b) for a, b in zip(before, result.means))
    h = np.concatenate([x.ravel() for x in result.precisions])
    assert np.all(np.isfinite(h)) and np.all(h > 0)
    if optimizer == "adamw":
        assert np.all(h == 1.0)
    for k in (
        "train_loss",
        "clip_fraction",
        "mean_logical_batch",
        "h_mean",
        "tau_class_cv",
    ):
        assert np.isfinite(result.metrics[k])


def test_ivon_hessian_warm_start(tiny_model, tiny_dataset):
    params = [p for _, p in wire_parameters(tiny_model)]
    global_h = [np.full(p.shape, 0.123, dtype=np.float32) for p in params]
    cfg = BLoRATrainConfig(
        optimizer="ivon", batch_size=16, noise_multiplier=1.0, ivon_beta2=1.0
    )
    result = run_local_round(tiny_model, tiny_dataset, cfg, global_precisions=global_h)
    for got, ref in zip(result.precisions, global_h):
        np.testing.assert_allclose(got, ref, rtol=1e-6)


def test_ivon_leaves_means_not_samples(tiny_model, tiny_dataset):
    cfg = BLoRATrainConfig(optimizer="ivon", batch_size=16, noise_multiplier=1.0)
    result = run_local_round(tiny_model, tiny_dataset, cfg)
    for got, (_, p) in zip(result.means, wire_parameters(tiny_model)):
        np.testing.assert_array_equal(got, p.detach().numpy())


class TestPriors:
    def test_noisy_counts_clip_and_noise(self):
        y = np.zeros((100, 4), dtype=np.float32)
        y[:, :4] = 1.0
        counts = noisy_label_counts(
            y, sigma=1e-9, clip=1.0, generator=np.random.default_rng(0)
        )
        np.testing.assert_allclose(counts, 100 * 0.5, rtol=1e-6)
        noisy = np.stack(
            [
                noisy_label_counts(y, 2.0, 1.0, np.random.default_rng(i))
                for i in range(2000)
            ]
        )
        assert noisy.std(axis=0).mean() == pytest.approx(2.0, rel=0.05)

    def test_log_odds_bias(self, tiny_model):
        prev = prevalence_from_counts(np.array([50.0, -3.0, 0.0, 10.0, 99.0, 1.0]), 100)
        bias = log_odds_bias(prev)
        assert np.all(np.isfinite(bias))
        assert bias[0] == pytest.approx(np.log(50.5 / 101 / (1 - 50.5 / 101)), rel=1e-5)
        apply_bias_prior(tiny_model, bias)
        np.testing.assert_allclose(tiny_model.classifier.bias.detach().numpy(), bias)


def test_hess_init_gives_target_posterior_std():
    from bayesian_lora.training import ivon_hess_init

    cfg = BLoRATrainConfig(ivon_init_std=1e-3, ivon_weight_decay=1e-4)
    h0 = ivon_hess_init(cfg, 1356.0)
    assert 1.0 / np.sqrt(1356.0 * (h0 + 1e-4)) == pytest.approx(1e-3, rel=1e-9)
    assert ivon_hess_init(BLoRATrainConfig(ivon_hess_init=0.5), 1356.0) == 0.5
