"""Classifier-bias priors: log-odds from public prevalences (epsilon = 0) or
from a DP release of L2-clipped per-record label vectors (accounted in RDP via
``accounting.gaussian_release_rdp``)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch


def label_matrix(
    examples: Sequence[Any], label_index: dict[str, int], num_labels: int
) -> np.ndarray:
    y = np.zeros((len(examples), num_labels), dtype=np.float32)
    for i, ex in enumerate(examples):
        codes = ex.all_icd10_codes if ex.all_icd10_codes else [ex.icd10_code]
        for code in codes:
            j = label_index.get(code)
            if j is not None and j < num_labels:
                y[i, j] = 1.0
    return y


def noisy_label_counts(
    y: np.ndarray,
    sigma: float,
    clip: float,
    generator: np.random.Generator | None = None,
) -> np.ndarray:
    if sigma <= 0 or clip <= 0:
        raise ValueError("sigma and clip must be > 0")
    rng = generator if generator is not None else np.random.default_rng()
    norms = np.linalg.norm(y, axis=1, keepdims=True)
    scale = np.minimum(1.0, clip / np.maximum(norms, 1e-12))
    total = (y * scale).sum(axis=0)
    return (total + rng.normal(0.0, sigma * clip, size=total.shape)).astype(np.float32)


def prevalence_from_counts(counts: np.ndarray, n: int) -> np.ndarray:
    return np.clip((np.maximum(counts, 0.0) + 0.5) / (n + 1.0), 1e-4, 1 - 1e-4)


def load_public_prevalence(
    path: str | Path, label_index: dict[str, int], num_labels: int
) -> np.ndarray:
    with open(path) as f:
        table = json.load(f)
    prev = table.get("prevalence", table)
    inv = {v: k for k, v in label_index.items() if v < num_labels}
    missing = [inv[j] for j in range(num_labels) if inv.get(j) not in prev]
    if missing:
        raise ValueError(f"public prior file {path} lacks codes: {missing}")
    return np.array([float(prev[inv[j]]) for j in range(num_labels)], dtype=np.float64)


def log_odds_bias(prevalence: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p = np.clip(prevalence, eps, 1 - eps)
    return np.log(p / (1 - p)).astype(np.float32)


def apply_bias_prior(model: torch.nn.Module, bias: np.ndarray) -> None:
    with torch.no_grad():
        target = model.classifier.bias
        if target.shape != bias.shape:
            raise ValueError(
                f"bias shape {bias.shape} != classifier.bias {tuple(target.shape)}"
            )
        target.copy_(torch.as_tensor(bias, dtype=target.dtype, device=target.device))
