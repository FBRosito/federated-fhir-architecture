from __future__ import annotations

from dataclasses import dataclass

import bayesian_lora.client as client_mod
import pytest
from bayesian_lora.accounting import poisson_epsilon
from bayesian_lora.client import BayesianLoRAClient
from bayesian_lora.plan import resolve

from ai_client.fl_client import FHIRFederatedClient


class TestPlan:
    def test_e0_is_legacy_sigma_and_baseline_epsilon(self):
        env = resolve("e0", "legacy_parity", 3)
        assert float(env["FL_NOISE_MULTIPLIER"]) == pytest.approx(0.4508)
        assert float(env["BLORA_EXPECTED_EPSILON"]) == pytest.approx(412.22, rel=1e-4)
        assert env["BLORA_TRAINER"] == "legacy" and env["FL_SEED"] == "3"

    @pytest.mark.parametrize("stage", ["e1_b64", "e1_b128", "e3", "e4_counts", "e5"])
    @pytest.mark.parametrize("regime", ["legacy_parity", "eps6.7", "eps2.42"])
    def test_calibrated_stages_hit_target(self, stage, regime):
        env = resolve(stage, regime, 0)
        assert float(env["BLORA_EXPECTED_EPSILON"]) == pytest.approx(
            float(env["BLORA_TARGET_EPSILON"]), rel=1e-3
        )
        assert env["BLORA_EXPERIMENT_TAG"] == f"{stage}_{regime}_seed0"

    def test_counts_stage_needs_more_noise(self):
        assert float(resolve("e2", "eps2.42", 0)["FL_NOISE_MULTIPLIER"]) > float(
            resolve("e1_b64", "eps2.42", 0)["FL_NOISE_MULTIPLIER"]
        )

    def test_e0_rejects_poisson_regime(self):
        with pytest.raises(ValueError):
            resolve("e0", "eps2.42", 0)


@dataclass
class _Ex:
    icd10_code: str
    uid: int


def _bare_client(**attrs) -> BayesianLoRAClient:
    c = BayesianLoRAClient.__new__(BayesianLoRAClient)
    c._train_examples = None
    c._eval_examples = None
    c._val_examples = None
    c._accountant = None
    c._counts_released = False
    c._noisy_counts = None
    c._dp_total_steps = 0
    c.partition_id = 0
    for k, v in attrs.items():
        setattr(c, k, v)
    return c


class TestClientSplitAndAccounting:
    def test_three_way_split_keeps_legacy_test_set(self, monkeypatch):
        train = [_Ex(f"C{i % 5}", i) for i in range(160)]
        test = [_Ex(f"C{i % 5}", 1000 + i) for i in range(40)]

        def fake_parent(self):
            self._train_examples, self._eval_examples = list(train), list(test)

        monkeypatch.setattr(FHIRFederatedClient, "_ensure_data", fake_parent)
        c = _bare_client(split="three_way")
        c._ensure_data()
        assert c._eval_examples == test
        tr, va = {e.uid for e in c._train_examples}, {e.uid for e in c._val_examples}
        assert not tr & va and tr | va == {e.uid for e in train}
        assert len(va) == 20

    def test_legacy_split_has_no_val(self, monkeypatch):
        def fake_parent(self):
            self._train_examples, self._eval_examples = [_Ex("A", 1)], [_Ex("A", 2)]

        monkeypatch.setattr(FHIRFederatedClient, "_ensure_data", fake_parent)
        c = _bare_client(split="legacy")
        c._ensure_data()
        assert c._val_examples is None

    def test_poisson_epsilon_accumulates_with_counts(self, monkeypatch):
        monkeypatch.setattr(client_mod, "_NOISE_MULTIPLIER", 2.0)
        monkeypatch.setattr(client_mod, "_COUNTS_SIGMA", 10.0)
        c = _bare_client(trainer="ivon", _counts_released=True)
        n, b = 1356, 64
        for _ in range(20):
            out = c._epsilon_metrics(
                {"dp_steps_this_round": 21.0, "dp_sample_rate": b / n}
            )
        assert out["epsilon_cumulative"] == pytest.approx(
            poisson_epsilon(n, b, 2.0, 20, sigma_counts=10.0), abs=1e-4
        )
        assert out["dp_total_steps"] == 420
