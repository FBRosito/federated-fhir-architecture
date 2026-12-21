"""PrecisionWeightedFedProx: precision-weighted merge of bayesian-lora payloads.

Weights per client k (n_k = num_examples):
  LoRA  uniform          lambda_k = n_k                      (== FedAvg/FedProx)
        coord_precision  lambda_k = n_k (h_k + prior)        (per coordinate)
  head  uniform          lambda_k = n_k
        class_precision  lambda_kc = n_k tau_kc, tau_kc = mean(h + prior) over U_c, W_c, b_c
        dp_counts        lambda_kc = max(noisy_count_kc, counts_floor)
Coordinates whose total weight is non-finite or <= MIN_TOTAL_WEIGHT fall back
to the n_k-weighted mean. The returned global precision is the n_k-weighted
mean of h_k (warm start for IVON's Hessian next round).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from bayesian_lora.payload import Payload
from bayesian_lora.training import class_precision
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedProx

from fl_server.server import NaNSafeMixin

log = logging.getLogger(__name__)

LORA_MODES = ("uniform", "coord_precision")
HEAD_MODES = ("uniform", "class_precision", "dp_counts")
MIN_TOTAL_WEIGHT = 1e-12


def _weighted_mean(
    tensors: Sequence[np.ndarray], weights: Sequence[np.ndarray], fallback: np.ndarray
) -> np.ndarray:
    stacked = np.stack([t.astype(np.float64) for t in tensors])
    w = np.stack(
        [
            np.broadcast_to(np.asarray(x, dtype=np.float64), stacked.shape[1:])
            for x in weights
        ]
    )
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    total = w.sum(axis=0)
    ok = total > MIN_TOTAL_WEIGHT
    merged = (w * stacked).sum(axis=0) / np.where(ok, total, 1.0)
    return np.where(ok, merged, fallback).astype(tensors[0].dtype)


def merge_payloads(
    payloads: Sequence[Payload],
    num_examples: Sequence[int],
    lora_mode: str = "uniform",
    head_mode: str = "uniform",
    prior: float = 0.0,
    counts_floor: float = 1.0,
) -> Payload:
    if lora_mode not in LORA_MODES:
        raise ValueError(f"lora_mode must be one of {LORA_MODES}")
    if head_mode not in HEAD_MODES:
        raise ValueError(f"head_mode must be one of {HEAD_MODES}")
    if not payloads:
        raise ValueError("no payloads to merge")
    ref = payloads[0]
    for p in payloads[1:]:
        if [m.shape for m in p.means] != [m.shape for m in ref.means]:
            raise ValueError("payload shapes differ across clients")

    n = np.asarray(num_examples, dtype=np.float64)
    n_total = n.sum()
    if n_total <= 0:
        raise ValueError("total num_examples must be > 0")
    fedavg_w = n / n_total

    def fedavg(i: int, field: str) -> np.ndarray:
        return sum(
            w * getattr(p, field)[i].astype(np.float64)
            for w, p in zip(fedavg_w, payloads)
        ).astype(ref.means[i].dtype)

    n_params = len(ref.means)
    n_lora = ref.n_lora
    means: list[np.ndarray] = []
    for i in range(n_params):
        fallback = fedavg(i, "means")
        is_head = i >= n_lora
        if not is_head:
            if lora_mode == "uniform":
                means.append(fallback)
                continue
            weights = [nk * (p.precisions[i] + prior) for nk, p in zip(n, payloads)]
        else:
            if head_mode == "uniform":
                means.append(fallback)
                continue
            if head_mode == "class_precision":
                per_class = [
                    nk * class_precision(p.precisions, prior)
                    for nk, p in zip(n, payloads)
                ]
            else:
                per_class = [
                    np.maximum(p.label_counts.astype(np.float64), counts_floor)
                    for p in payloads
                ]
            shape = ref.means[i].shape
            weights = [pc.reshape((-1,) + (1,) * (len(shape) - 1)) for pc in per_class]
        means.append(_weighted_mean([p.means[i] for p in payloads], weights, fallback))

    precisions = [fedavg(i, "precisions") for i in range(n_params)]
    return Payload(
        means=means,
        precisions=precisions,
        label_counts=np.zeros_like(ref.label_counts),
    )


class _PrecisionAggregation:
    lora_mode: str
    head_mode: str
    precision_prior: float
    counts_floor: float

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list,
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        if not results:
            return None, {}
        if not self.accept_failures and failures:
            return None, {}
        payloads = [
            Payload.from_ndarrays(parameters_to_ndarrays(r.parameters))
            for _, r in results
        ]
        merged = merge_payloads(
            payloads,
            [r.num_examples for _, r in results],
            lora_mode=self.lora_mode,
            head_mode=self.head_mode,
            prior=self.precision_prior,
            counts_floor=self.counts_floor,
        )
        metrics: dict[str, Scalar] = {}
        if self.fit_metrics_aggregation_fn:
            metrics = self.fit_metrics_aggregation_fn(
                [(r.num_examples, r.metrics) for _, r in results]
            )
        log.info(
            "Round %d: merged %d payloads (lora=%s, head=%s)",
            server_round,
            len(payloads),
            self.lora_mode,
            self.head_mode,
        )
        return ndarrays_to_parameters(merged.to_ndarrays()), metrics


class PrecisionWeightedFedProx(NaNSafeMixin, _PrecisionAggregation, FedProx):
    def __init__(
        self,
        *,
        lora_mode: str = "uniform",
        head_mode: str = "uniform",
        precision_prior: float = 0.0,
        counts_floor: float = 1.0,
        **kwargs,
    ) -> None:
        if lora_mode not in LORA_MODES:
            raise ValueError(f"lora_mode must be one of {LORA_MODES}")
        if head_mode not in HEAD_MODES:
            raise ValueError(f"head_mode must be one of {HEAD_MODES}")
        super().__init__(**kwargs)
        self.lora_mode = lora_mode
        self.head_mode = head_mode
        self.precision_prior = precision_prior
        self.counts_floor = counts_floor

    def __repr__(self) -> str:
        return f"PrecisionWeightedFedProx(lora={self.lora_mode}, head={self.head_mode})"
