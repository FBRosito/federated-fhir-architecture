from __future__ import annotations

import numpy as np
import pytest
from bayesian_lora.aggregation import PrecisionWeightedFedProx, merge_payloads
from bayesian_lora.payload import Payload
from flwr.common import (
    Code,
    FitRes,
    Status,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.strategy.aggregate import aggregate
from tests.conftest import make_tiny_model

from ai_client.model_setup_bert import get_bert_parameters, set_bert_parameters

C, D = 4, 3


def _payload(seed: int, h: float | np.ndarray = 1.0, counts=None) -> Payload:
    rng = np.random.default_rng(seed)
    means = [
        rng.normal(size=(2, 5)).astype(np.float32),
        rng.normal(size=(5, 2)).astype(np.float32),
        rng.normal(size=(C, D)).astype(np.float32),
        rng.normal(size=(C, D)).astype(np.float32),
        rng.normal(size=(C,)).astype(np.float32),
    ]
    if isinstance(h, list):
        precisions = [np.asarray(x, dtype=np.float32) for x in h]
    else:
        precisions = [np.full(m.shape, h, dtype=np.float32) for m in means]
    lc = (
        np.zeros(C, dtype=np.float32)
        if counts is None
        else np.asarray(counts, dtype=np.float32)
    )
    return Payload(means, precisions, lc)


def _fedavg(payloads, ns):
    return aggregate([(p.means, n) for p, n in zip(payloads, ns)])


def _fit_res(payload: Payload, n: int) -> FitRes:
    return FitRes(
        status=Status(code=Code.OK, message=""),
        parameters=ndarrays_to_parameters(payload.to_ndarrays()),
        num_examples=n,
        metrics={},
    )


NS = [100, 250, 50]


class TestFedAvgDegeneration:
    @pytest.mark.parametrize("lora_mode", ["uniform", "coord_precision"])
    @pytest.mark.parametrize("head_mode", ["uniform", "class_precision"])
    def test_equal_precisions_give_fedavg(self, lora_mode, head_mode):
        payloads = [_payload(s, h=3.7) for s in range(3)]
        merged = merge_payloads(payloads, NS, lora_mode, head_mode, prior=1e-4)
        for got, ref in zip(merged.means, _fedavg(payloads, NS)):
            np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-7)

    def test_strategy_uniform_equals_flower_fedavg(self):
        payloads = [_payload(s, h=float(s + 1)) for s in range(3)]
        strat = PrecisionWeightedFedProx(
            proximal_mu=0.01, lora_mode="uniform", head_mode="uniform"
        )
        params, _ = strat.aggregate_fit(
            1, [(None, _fit_res(p, n)) for p, n in zip(payloads, NS)], []
        )
        out = Payload.from_ndarrays(parameters_to_ndarrays(params))
        for got, ref in zip(out.means, _fedavg(payloads, NS)):
            np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-7)


class TestPrecisionWeighting:
    def test_coordinate_weighting_pulls_toward_precise_client(self):
        a, b = _payload(0, h=1000.0), _payload(1, h=1e-3)
        merged = merge_payloads([a, b], [100, 100], "coord_precision", "uniform")
        np.testing.assert_allclose(merged.means[0], a.means[0], atol=1e-3)

    def test_class_precision_is_row_wise(self):
        ha = [
            np.ones((2, 5)),
            np.ones((5, 2)),
            np.ones((C, D)),
            np.ones((C, D)),
            np.ones(C),
        ]
        hb = [x.copy() for x in ha]
        for k in (2, 3, 4):
            ha[k][0] *= 1e6
            hb[k][1] *= 1e6
        a, b = _payload(0, h=[x.astype(np.float32) for x in ha]), _payload(
            1, h=[x.astype(np.float32) for x in hb]
        )
        merged = merge_payloads([a, b], [100, 100], "uniform", "class_precision")
        for k in (2, 3, 4):
            np.testing.assert_allclose(merged.means[k][0], a.means[k][0], atol=1e-4)
            np.testing.assert_allclose(merged.means[k][1], b.means[k][1], atol=1e-4)
        np.testing.assert_allclose(
            merged.means[0], _fedavg([a, b], [100, 100])[0], rtol=1e-6
        )

    def test_dp_counts_weights_and_floor(self):
        a = _payload(0, counts=[1000.0, -5.0, 0.0, 10.0])
        b = _payload(1, counts=[1.0, 1000.0, 0.0, 10.0])
        merged = merge_payloads(
            [a, b], [100, 100], "uniform", "dp_counts", counts_floor=1.0
        )
        bias = merged.means[4]
        assert bias[0] == pytest.approx(
            (1000 * a.means[4][0] + b.means[4][0]) / 1001, rel=1e-5
        )
        assert bias[1] == pytest.approx(
            (a.means[4][1] + 1000 * b.means[4][1]) / 1001, rel=1e-5
        )
        assert bias[2] == pytest.approx(0.5 * (a.means[4][2] + b.means[4][2]), rel=1e-5)

    def test_global_precision_is_n_weighted_mean(self):
        payloads = [_payload(s, h=float(s + 1)) for s in range(3)]
        merged = merge_payloads(payloads, NS, "coord_precision", "class_precision")
        expected = sum(n * (s + 1) for s, n in enumerate(NS)) / sum(NS)
        np.testing.assert_allclose(merged.precisions[0], expected, rtol=1e-6)
        assert np.all(merged.label_counts == 0)


class TestNumericalSafety:
    def test_zero_total_precision_falls_back_to_fedavg(self):
        payloads = [_payload(s, h=0.0) for s in range(3)]
        merged = merge_payloads(
            payloads, NS, "coord_precision", "class_precision", prior=0.0
        )
        for got, ref in zip(merged.means, _fedavg(payloads, NS)):
            assert np.all(np.isfinite(got))
            np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-7)

    def test_nan_or_negative_precision_gets_zero_weight(self):
        good = _payload(0, h=1.0)
        bad_h = [np.full(m.shape, np.nan, dtype=np.float32) for m in good.means]
        bad_h[0][:] = -1.0
        bad = _payload(1, h=bad_h)
        merged = merge_payloads(
            [good, bad], [100, 100], "coord_precision", "class_precision"
        )
        for i in range(5):
            np.testing.assert_allclose(merged.means[i], good.means[i], rtol=1e-6)

    def test_nan_client_dropped_by_nansafe_mixin(self):
        payloads = [_payload(s) for s in range(3)]
        poisoned = _payload(9)
        poisoned.means[0][0, 0] = np.nan
        strat = PrecisionWeightedFedProx(
            proximal_mu=0.01, lora_mode="coord_precision", head_mode="class_precision"
        )
        results = [(None, _fit_res(p, n)) for p, n in zip(payloads, NS)] + [
            (None, _fit_res(poisoned, 10))
        ]
        params, _ = strat.aggregate_fit(1, results, [])
        out = Payload.from_ndarrays(parameters_to_ndarrays(params))
        expected = merge_payloads(payloads, NS, "coord_precision", "class_precision")
        for got, ref in zip(out.means, expected.means):
            np.testing.assert_allclose(got, ref)

    def test_invalid_modes_rejected(self):
        with pytest.raises(ValueError):
            PrecisionWeightedFedProx(proximal_mu=0.01, lora_mode="bogus")
        with pytest.raises(ValueError):
            merge_payloads([_payload(0)], [1], head_mode="bogus")


class TestShapes:
    def test_real_plmicd_payload_roundtrip(self):
        models = [make_tiny_model(seed=s) for s in range(3)]
        payloads = [Payload.from_means(get_bert_parameters(m)) for m in models]
        assert payloads[0].n_lora == 8
        wire = payloads[0].to_ndarrays()
        assert len(wire) == 2 * len(payloads[0].means) + 1
        merged = merge_payloads(
            [Payload.from_ndarrays(p.to_ndarrays()) for p in payloads],
            [10, 20, 30],
            "coord_precision",
            "class_precision",
        )
        target = make_tiny_model(seed=7)
        set_bert_parameters(target, merged.means)
        for got, ref in zip(get_bert_parameters(target), merged.means):
            np.testing.assert_allclose(got, ref)

    def test_payload_validation(self):
        p = _payload(0)
        with pytest.raises(ValueError):
            Payload.from_ndarrays(p.to_ndarrays()[:-1])
        with pytest.raises(ValueError):
            Payload(p.means, p.precisions[:-1], p.label_counts)
        with pytest.raises(ValueError):
            Payload(p.means, p.precisions, np.zeros(C + 1, dtype=np.float32))
        bad = [x.copy() for x in p.precisions]
        bad[0] = np.ones((3, 3), dtype=np.float32)
        with pytest.raises(ValueError):
            Payload(p.means, bad, p.label_counts)

    def test_mismatched_client_shapes_rejected(self):
        a = _payload(0)
        b = _payload(1)
        b.means[0] = np.zeros((3, 5), dtype=np.float32)
        b.precisions[0] = np.ones((3, 5), dtype=np.float32)
        with pytest.raises(ValueError):
            merge_payloads([a, b], [1, 1])
