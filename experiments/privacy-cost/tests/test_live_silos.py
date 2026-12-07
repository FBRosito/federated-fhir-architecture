"""Tests for privacy_cost.live_silos -- exercised against a fake
fetch_training_examples() so they don't need a live FHIR server."""

from __future__ import annotations

from dataclasses import dataclass

import pytest


@dataclass
class _FakeExample:
    partition_note: str


@dataclass
class _FakeStats:
    warnings: list[str]


def _install_fake_fetch(monkeypatch, examples, warnings=None):
    import ai_client.fhir_consumer as fhir_consumer

    def _fake_fetch(url):
        return examples, _FakeStats(warnings=warnings or [])

    monkeypatch.setattr(fhir_consumer, "fetch_training_examples", _fake_fetch)


class TestMeasureLiveSiloSizes:
    def test_counts_examples_per_partition_tag(self, monkeypatch):
        examples = [
            _FakeExample(partition_note="partition_id=0 foo") for _ in range(3)
        ] + [_FakeExample(partition_note="partition_id=1 foo") for _ in range(5)]
        _install_fake_fetch(monkeypatch, examples)

        from privacy_cost.live_silos import measure_live_silo_sizes

        sizes = measure_live_silo_sizes("http://fake", n_silos=2)
        assert sizes.counts == (3, 5)
        assert sizes.untagged == 0

    def test_untagged_examples_are_counted_separately(self, monkeypatch):
        examples = [
            _FakeExample(partition_note="partition_id=0 foo"),
            _FakeExample(partition_note="no tag here"),
        ]
        _install_fake_fetch(monkeypatch, examples)

        from privacy_cost.live_silos import measure_live_silo_sizes

        sizes = measure_live_silo_sizes("http://fake", n_silos=1)
        assert sizes.counts == (1,)
        assert sizes.untagged == 1

    def test_raises_on_empty_fetch(self, monkeypatch):
        _install_fake_fetch(monkeypatch, [])

        from privacy_cost.live_silos import measure_live_silo_sizes

        with pytest.raises(RuntimeError):
            measure_live_silo_sizes("http://fake", n_silos=5)

    def test_mean(self, monkeypatch):
        examples = [
            _FakeExample(partition_note="partition_id=0 foo") for _ in range(10)
        ] + [_FakeExample(partition_note="partition_id=1 foo") for _ in range(20)]
        _install_fake_fetch(monkeypatch, examples)

        from privacy_cost.live_silos import measure_live_silo_sizes

        assert measure_live_silo_sizes("http://fake", n_silos=2).mean == 15.0


class TestMeasureLiveTrainSplitSizes:
    def test_train_split_is_smaller_than_raw_count(self, monkeypatch):
        # Real regression: an earlier version of this module measured the
        # raw fetched count (partition_id=N and stop there) and treated it
        # as n. DP-SGD subsampling actually draws from _stratified_split's
        # train set, which is ~80% of the raw count (default train_ratio),
        # not the raw count itself -- see this module's docstring for the
        # live run that caught this (k=155/1550, not k=192/1917).
        examples = [
            _FakeExample(partition_note="partition_id=0 foo") for _ in range(1917)
        ]
        _install_fake_fetch(monkeypatch, examples)

        from privacy_cost.live_silos import (
            measure_live_silo_sizes,
            measure_live_train_split_sizes,
        )

        raw = measure_live_silo_sizes("http://fake", n_silos=1)
        train = measure_live_train_split_sizes("http://fake", n_silos=1)
        assert raw.counts == (1917,)
        assert train.counts[0] < raw.counts[0]
        # default train_ratio=0.8, one stratification group (all examples
        # share the fallback "unknown" icd10_code here): floor(1917*0.8).
        assert train.counts == (1533,)


class TestSilosForEqualization:
    def test_k_derived_from_train_split_n_and_sample_rate(self, monkeypatch):
        examples = [
            _FakeExample(partition_note="partition_id=0 foo") for _ in range(1917)
        ]
        _install_fake_fetch(monkeypatch, examples)

        from privacy_cost.live_silos import silos_for_equalization

        silos = silos_for_equalization("http://fake", sample_rate=0.1, n_silos=1)
        # n is the train-split size (1533), not the raw fetch count (1917).
        assert silos == ((153, 1533),)  # max(1, int(1533*0.1)) == 153

    def test_k_is_at_least_one_for_tiny_silos(self, monkeypatch):
        examples = [_FakeExample(partition_note="partition_id=0 foo") for _ in range(3)]
        _install_fake_fetch(monkeypatch, examples)

        from privacy_cost.live_silos import silos_for_equalization

        silos = silos_for_equalization("http://fake", sample_rate=0.1, n_silos=1)
        # train split of 3 examples (one stratification group): floor(3*0.8)=2.
        assert silos == ((1, 2),)
