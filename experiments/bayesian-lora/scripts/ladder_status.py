"""Ladder progress and results from the per-silo round JSONL logs.

Usage: python scripts/ladder_status.py [logs_dir]
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

COLUMNS = (
    ("micro_f1", "eval", "microF1"),
    ("macro_f1", "eval", "macroF1"),
    ("pp_micro_f1", "eval", "ppF1"),
    ("auc_roc_macro", "eval", "AUCmac"),
    ("threshold", "eval", "thr"),
    ("train_loss", "fit", "loss"),
    ("epsilon_cumulative", "fit", "eps"),
    ("tau_class_cv", "fit", "tauCV"),
)
TAG_RE = re.compile(r"^(?P<group>.+)_seed(?P<seed>\d+)$")


def _mean(values: list[float]) -> float:
    vals = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return statistics.mean(vals) if vals else math.nan


def run_summary(run_dir: Path) -> tuple[int, dict[str, float]] | None:
    files = list(run_dir.glob("*/round_*.jsonl"))
    if not files:
        return None
    last = max(int(f.stem.split("_")[1]) for f in files)
    rows = [json.loads(f.read_text().splitlines()[-1]) for f in files if int(f.stem.split("_")[1]) == last]
    return last, {key: _mean([r.get(section, {}).get(key) for r in rows]) for key, section, _ in COLUMNS}


def _fmt(v: float) -> str:
    if math.isnan(v):
        return "-"
    return f"{v:.1e}" if 0 < abs(v) < 1e-3 else f"{v:.4f}"


def main() -> None:
    logs = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "logs")
    header = f"{'run':30s} {'round':>6s} " + " ".join(f"{label:>8s}" for *_, label in COLUMNS)
    print(header)
    groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    for run_dir in sorted(p for p in logs.iterdir() if p.is_dir()):
        summary = run_summary(run_dir)
        if summary is None:
            continue
        last, metrics = summary
        print(f"{run_dir.name:30s} {last:>6d} " + " ".join(f"{_fmt(metrics[k]):>8s}" for k, *_ in COLUMNS))
        match = TAG_RE.match(run_dir.name)
        if match:
            groups[match["group"]].append(metrics)

    print(
        f"\n{'stage (mean ± std over seeds)':30s} {'seeds':>6s} "
        + " ".join(f"{label:>15s}" for *_, label in COLUMNS[:4])
    )
    for group, runs in groups.items():
        cells = []
        for key, *_ in COLUMNS[:4]:
            vals = [r[key] for r in runs if math.isfinite(r[key])]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            cells.append(f"{statistics.mean(vals):.4f} ± {sd:.4f}" if vals else "-")
        print(f"{group:30s} {len(runs):>6d} " + " ".join(f"{c:>15s}" for c in cells))


if __name__ == "__main__":
    main()
