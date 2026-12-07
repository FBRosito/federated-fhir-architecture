from __future__ import annotations

import bayesian_lora.postprocess as pp
import numpy as np
import pytest
from bayesian_lora.postprocess import (
    ClinicalPostProcessor,
    LeakageError,
    Split,
    apply_exclusions,
    exclusive_pairs,
    per_class_thresholds,
    score_report,
    sibling_groups,
    smooth_siblings,
    tune_global_threshold,
)
from tests.conftest import TOP50_CODES

TOY_INDEX = {"A419": 0, "A4151": 1, "I480": 2, "I4891": 3, "R55": 4, "F29": 5}


def _synthetic(n: int, seed: int, name: str) -> Split:
    rng = np.random.default_rng(seed)
    y = (rng.random((n, 6)) < np.array([0.3, 0.1, 0.2, 0.2, 0.05, 0.4])).astype(int)
    y[y[:, 0] == 1, 1] = 0
    y[y[:, 2] == 1, 3] = 0
    s = np.clip(0.35 * y + rng.random((n, 6)) * 0.6, 0, 1)
    return Split(name, y, s)


class TestNoTestLeakage:
    def test_global_threshold_refuses_test(self):
        with pytest.raises(LeakageError):
            tune_global_threshold(_synthetic(50, 0, "test"))

    def test_postprocessor_refuses_test(self):
        with pytest.raises(LeakageError):
            ClinicalPostProcessor().fit(_synthetic(50, 0, "test"), TOY_INDEX)

    def test_score_report_tunes_only_on_val(self, monkeypatch):
        val, test = _synthetic(300, 1, "val"), _synthetic(300, 2, "test")
        seen_threshold, seen_per_class = [], []
        real_fot, real_pct = pp.find_optimal_threshold, pp.per_class_thresholds

        def spy_fot(y_true, y_score, *a, **k):
            seen_threshold.append(y_true)
            return real_fot(y_true, y_score, *a, **k)

        def spy_pct(y_true, y_score, *a, **k):
            seen_per_class.append(y_true)
            return real_pct(y_true, y_score, *a, **k)

        monkeypatch.setattr(pp, "find_optimal_threshold", spy_fot)
        monkeypatch.setattr(pp, "per_class_thresholds", spy_pct)
        report = score_report(test, val=val, label_index=TOY_INDEX, postprocess=True)
        assert seen_threshold and seen_per_class
        assert all(y is val.y_true for y in seen_threshold + seen_per_class)
        assert {
            "micro_f1",
            "macro_f1",
            "threshold",
            "pp_micro_f1",
            "legacy_micro_f1",
        } <= report.keys()

    def test_score_report_requires_test_split(self):
        with pytest.raises(ValueError):
            score_report(_synthetic(20, 0, "val"))

    def test_without_val_only_legacy_metrics(self):
        report = score_report(_synthetic(100, 0, "test"))
        assert "micro_f1" not in report and "legacy_micro_f1" in report


class TestSiblingRules:
    def test_real_top50_has_8_groups_18_codes(self):
        top50 = {code: i for i, code in enumerate(TOP50_CODES)}
        groups = sibling_groups(top50, 50)
        inv = {v: k for k, v in top50.items()}
        cats = sorted(inv[g[0]][:3] for g in groups)
        assert len(groups) == 8
        assert sum(len(g) for g in groups) == 18
        assert cats == ["A41", "F10", "I13", "I25", "I48", "I50", "L03", "R07"]

    def test_exclusive_pairs_learned_from_cooccurrence(self):
        y = np.array(
            [
                [1, 0, 1, 1],
                [0, 1, 1, 1],
                [1, 0, 0, 1],
                [0, 1, 1, 0],
                [1, 0, 1, 1],
                [0, 1, 0, 1],
            ]
        )
        pairs = exclusive_pairs(y, [[0, 1], [2, 3]], max_rate=0.01, min_support=3)
        assert pairs == [(0, 1)]

    def test_exclusion_keeps_higher_score(self):
        y_pred = np.array([[1, 1, 1], [1, 1, 0]])
        scores = np.array([[0.9, 0.6, 0.7], [0.4, 0.8, 0.1]])
        out = apply_exclusions(y_pred, scores, [(0, 1)])
        assert out.tolist() == [[1, 0, 1], [0, 1, 0]]

    def test_smoothing_zero_is_identity(self):
        s = np.random.default_rng(0).random((5, 4))
        assert smooth_siblings(s, [[0, 1]], 0.0) is s

    def test_smoothing_moves_toward_group_evidence(self):
        s = np.array([[0.9, 0.1, 0.5]])
        out = smooth_siblings(s, [[0, 1]], 0.5)
        assert out[0, 1] > 0.1 and out[0, 2] == 0.5


class TestPerClassThresholds:
    def test_no_positive_class_uses_global(self):
        y = np.zeros((20, 2), dtype=int)
        y[:5, 0] = 1
        s = np.random.default_rng(0).random((20, 2))
        t = per_class_thresholds(y, s, global_threshold=0.33, shrinkage=10.0)
        assert t[1] == 0.33

    def test_shrinkage_interpolates(self):
        rng = np.random.default_rng(0)
        y = (rng.random((400, 1)) < 0.5).astype(int)
        s = np.clip(0.5 * y + 0.4 * rng.random((400, 1)), 0, 1)
        raw = per_class_thresholds(y, s, 0.05, shrinkage=0.0)[0]
        shrunk = per_class_thresholds(y, s, 0.05, shrinkage=1e9)[0]
        mid = per_class_thresholds(y, s, 0.05, shrinkage=float(y.sum()))[0]
        assert shrunk == pytest.approx(0.05, abs=1e-6)
        assert mid == pytest.approx(0.5 * (raw + 0.05))

    def test_postprocessor_not_worse_than_global_on_val(self):
        val = _synthetic(600, 3, "val")
        proc = ClinicalPostProcessor(shrinkage=0.0, smoothing_grid=(0.0,)).fit(
            val, TOY_INDEX
        )
        from sklearn.metrics import f1_score

        t = tune_global_threshold(val)
        base = f1_score(val.y_true, val.y_score >= t, average="micro")
        tuned = f1_score(val.y_true, proc.predict(val.y_score), average="micro")
        assert tuned >= base - 1e-9

    def test_predict_before_fit_raises(self):
        with pytest.raises(RuntimeError):
            ClinicalPostProcessor().predict(np.zeros((1, 6)))
