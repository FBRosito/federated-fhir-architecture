"""Live per-silo dataset sizes, queried at launch time.

The record-level accountant needs (k, n) per silo -- optimizer steps per
round and local train-set size -- where n is the size of the TRAIN split
each silo's DP-SGD subsampling actually draws from
(`ai_client.fl_client._ensure_data`: fetch -> filter by partition tag ->
`_stratified_split(examples)` -> `self._train_examples`), not the raw
per-silo example count (~80% of it). Sizes are measured live rather than
hardcoded so they stay correct if the dataset, partitioning or train_ratio
change.
"""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass


def fhir_url() -> str:
    return os.environ.get("FHIR_SERVER_URL", "http://localhost:8080/fhir").rstrip("/")


@dataclass(frozen=True)
class SiloSizes:
    counts: tuple[int, ...]  # per-silo n, index = partition_id
    untagged: int

    @property
    def mean(self) -> float:
        return sum(self.counts) / len(self.counts)


def measure_live_silo_sizes(url: str, n_silos: int = 5) -> SiloSizes:
    """Raw per-silo example counts (before the train/eval split).

    Same logic as scripts/preflight_check.py::check_examples_per_silo --
    useful for cross-checking against preflight itself, but NOT what DP-SGD
    subsampling uses as n (see measure_live_train_split_sizes for that).
    """
    from ai_client.fhir_consumer import fetch_training_examples

    examples, stats = fetch_training_examples(url)
    if not examples:
        raise RuntimeError(
            f"fetch_training_examples() returned 0 examples from {url}. "
            f"Warnings: {stats.warnings}"
        )

    per_silo: dict[int, list] = defaultdict(list)
    untagged = 0
    for ex in examples:
        note = ex.partition_note or ""
        for pid in range(n_silos):
            if f"partition_id={pid}" in note:
                per_silo[pid].append(ex)
                break
        else:
            untagged += 1

    counts = tuple(len(per_silo.get(i, [])) for i in range(n_silos))
    return SiloSizes(counts=counts, untagged=untagged)


def measure_live_train_split_sizes(url: str, n_silos: int = 5) -> SiloSizes:
    """Per-silo TRAIN-split example counts -- the n DP-SGD subsampling
    actually uses. Replicates ai_client.fl_client._ensure_data() exactly:
    fetch -> filter by partition tag -> _stratified_split(examples)
    (default train_ratio=0.8, seed=42) -> len(train).
    """
    from ai_client.fhir_consumer import fetch_training_examples
    from ai_client.fl_client import _stratified_split

    examples, stats = fetch_training_examples(url)
    if not examples:
        raise RuntimeError(
            f"fetch_training_examples() returned 0 examples from {url}. "
            f"Warnings: {stats.warnings}"
        )

    per_silo_examples: dict[int, list] = defaultdict(list)
    untagged = 0
    for ex in examples:
        note = ex.partition_note or ""
        for pid in range(n_silos):
            if f"partition_id={pid}" in note:
                per_silo_examples[pid].append(ex)
                break
        else:
            untagged += 1

    counts = []
    for pid in range(n_silos):
        train, _eval = _stratified_split(per_silo_examples.get(pid, []))
        counts.append(len(train))
    return SiloSizes(counts=tuple(counts), untagged=untagged)


def silos_for_equalization(
    url: str, sample_rate: float, n_silos: int = 5
) -> tuple[tuple[int, int], ...]:
    """(k, n) per silo for MethodConfig.silos, with n the live-measured
    TRAIN-split size (see measure_live_train_split_sizes) and k derived
    from it.

    k = max(1, int(n * sample_rate)) -- the same formula the production
    DP-SGD path uses (ai_client/src/ai_client/model_setup_bert.py, DP
    branch: "k = max(1, int(n_total * q))").
    """
    sizes = measure_live_train_split_sizes(url, n_silos=n_silos)
    return tuple((max(1, int(n * sample_rate)), n) for n in sizes.counts)
