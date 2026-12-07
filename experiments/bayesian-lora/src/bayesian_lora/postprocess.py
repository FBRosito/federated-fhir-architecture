"""Leakage-safe threshold tuning and ICD-10 sibling post-processing.

Every tuning entry point takes a ``Split`` and refuses ``name == "test"``.
Thresholds/rules are fitted on the silo's local ``val`` split and kept local,
so they are never released and cost no epsilon. The ``legacy_*`` metrics in
``score_report`` reproduce the original protocol (threshold tuned on the
evaluated set itself) purely for comparability with the legacy baseline runs.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import f1_score

from evaluation.icd_metrics import compute_icd_metrics, find_optimal_threshold

PER_CLASS_GRID = np.round(np.arange(0.02, 0.91, 0.02), 2)
SMOOTHING_GRID = (0.0, 0.1, 0.25, 0.5)


class LeakageError(RuntimeError):
    pass


@dataclass(frozen=True)
class Split:
    name: str
    y_true: np.ndarray
    y_score: np.ndarray

    def __post_init__(self) -> None:
        if self.y_true.shape != self.y_score.shape:
            raise ValueError(
                f"{self.name}: y_true {self.y_true.shape} vs y_score {self.y_score.shape}"
            )


def require_tuning_split(split: Split) -> None:
    if split.name == "test":
        raise LeakageError("tuning on the test split is forbidden")


def tune_global_threshold(split: Split) -> float:
    require_tuning_split(split)
    return float(find_optimal_threshold(split.y_true, split.y_score))


def sibling_groups(
    label_index: dict[str, int], num_labels: int | None = None
) -> list[list[int]]:
    by_cat: dict[str, list[int]] = defaultdict(list)
    for code, idx in label_index.items():
        if num_labels is None or idx < num_labels:
            by_cat[code.replace(".", "")[:3]].append(idx)
    return [sorted(v) for _cat, v in sorted(by_cat.items()) if len(v) > 1]


def per_class_thresholds(
    y_true: np.ndarray,
    y_score: np.ndarray,
    global_threshold: float,
    shrinkage: float,
    grid: np.ndarray = PER_CLASS_GRID,
) -> np.ndarray:
    n_labels = y_true.shape[1]
    out = np.full(n_labels, global_threshold, dtype=np.float64)
    for c in range(n_labels):
        pos = int(y_true[:, c].sum())
        if pos == 0:
            continue
        preds = y_score[:, c][None, :] >= grid[:, None]
        tp = (preds & (y_true[:, c][None, :] == 1)).sum(axis=1)
        fp = preds.sum(axis=1) - tp
        f1 = 2 * tp / np.maximum(2 * tp + fp + (pos - tp), 1)
        best = float(grid[int(np.argmax(f1))])
        w = pos / (pos + shrinkage) if shrinkage > 0 else 1.0
        out[c] = w * best + (1 - w) * global_threshold
    return out


def smooth_siblings(
    scores: np.ndarray, groups: list[list[int]], lam: float
) -> np.ndarray:
    if lam == 0.0 or not groups:
        return scores
    out = scores.copy()
    for g in groups:
        any_sib = 1.0 - np.prod(1.0 - scores[:, g], axis=1, keepdims=True)
        out[:, g] = (1 - lam) * scores[:, g] + lam * any_sib
    return out


def exclusive_pairs(
    y_true: np.ndarray,
    groups: list[list[int]],
    max_rate: float,
    min_support: int,
) -> list[tuple[int, int]]:
    pairs = []
    for g in groups:
        for a_pos, a in enumerate(g):
            for b in g[a_pos + 1 :]:
                both = int(((y_true[:, a] == 1) & (y_true[:, b] == 1)).sum())
                either = int(((y_true[:, a] == 1) | (y_true[:, b] == 1)).sum())
                if either >= min_support and both / either <= max_rate:
                    pairs.append((a, b))
    return pairs


def apply_exclusions(
    y_pred: np.ndarray, scores: np.ndarray, pairs: list[tuple[int, int]]
) -> np.ndarray:
    out = y_pred.copy()
    for a, b in pairs:
        both = (out[:, a] == 1) & (out[:, b] == 1)
        drop_a = both & (scores[:, a] < scores[:, b])
        drop_b = both & ~drop_a
        out[drop_a, a] = 0
        out[drop_b, b] = 0
    return out


@dataclass
class ClinicalPostProcessor:
    shrinkage: float = 10.0
    exclusion_max_rate: float = 0.01
    exclusion_min_support: int = 5
    smoothing_grid: tuple[float, ...] = SMOOTHING_GRID
    groups: list[list[int]] = field(default_factory=list)
    thresholds: np.ndarray | None = None
    smoothing: float = 0.0
    exclusions: list[tuple[int, int]] = field(default_factory=list)
    global_threshold: float = 0.5

    def fit(self, split: Split, label_index: dict[str, int]) -> ClinicalPostProcessor:
        require_tuning_split(split)
        n_labels = split.y_true.shape[1]
        self.groups = sibling_groups(label_index, n_labels)
        self.exclusions = exclusive_pairs(
            split.y_true,
            self.groups,
            self.exclusion_max_rate,
            self.exclusion_min_support,
        )
        best = (-1.0, 0.0, None, 0.5)
        for lam in self.smoothing_grid:
            s = smooth_siblings(split.y_score, self.groups, lam)
            t_glob = float(find_optimal_threshold(split.y_true, s))
            t = per_class_thresholds(split.y_true, s, t_glob, self.shrinkage)
            y_pred = apply_exclusions((s >= t).astype(int), s, self.exclusions)
            f1 = float(f1_score(split.y_true, y_pred, average="micro", zero_division=0))
            if f1 > best[0]:
                best = (f1, lam, t, t_glob)
        _f1, self.smoothing, self.thresholds, self.global_threshold = best
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        if self.thresholds is None:
            raise RuntimeError("fit() must be called before predict()")
        s = smooth_siblings(scores, self.groups, self.smoothing)
        return apply_exclusions((s >= self.thresholds).astype(int), s, self.exclusions)


def score_report(
    test: Split,
    val: Split | None = None,
    label_index: dict[str, int] | None = None,
    postprocess: bool = False,
) -> dict[str, float]:
    if test.name != "test":
        raise ValueError(f"score_report expects the test split, got {test.name!r}")
    legacy = compute_icd_metrics(test.y_true, test.y_score)
    report = {f"legacy_{k}": v for k, v in legacy.to_flat_dict().items()}
    report["legacy_threshold"] = legacy.threshold
    if val is None:
        return report

    t = tune_global_threshold(val)
    honest = compute_icd_metrics(test.y_true, test.y_score, threshold=t)
    report.update(honest.to_flat_dict())
    report["threshold"] = t

    if postprocess:
        if label_index is None:
            raise ValueError("postprocess=True requires label_index")
        pp = ClinicalPostProcessor().fit(val, label_index)
        y_pred = pp.predict(test.y_score)
        report["pp_micro_f1"] = float(
            f1_score(test.y_true, y_pred, average="micro", zero_division=0)
        )
        report["pp_macro_f1"] = float(
            f1_score(test.y_true, y_pred, average="macro", zero_division=0)
        )
        report["pp_smoothing"] = pp.smoothing
        report["pp_n_exclusions"] = float(len(pp.exclusions))
        report["pp_threshold_mean"] = float(np.mean(pp.thresholds))
    return report
