"""Tests for fl_server.server's checkpoint/resume hooks.

Exercises the actual functions the live server calls
(_save_server_checkpoint_if_resume_enabled, _load_initial_parameters_if_resuming)
without spinning up gRPC/Flower's aggregation machinery -- those are pure
functions of (env vars, parameters), easy to test directly.
"""

from __future__ import annotations

import numpy as np
import pytest
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

import fl_server.server as server_module


@pytest.fixture(autouse=True)
def _clear_resume_env(monkeypatch):
    monkeypatch.setattr(server_module, "RESUME_RUN_ID", "")
    monkeypatch.setattr(server_module, "RESUME_CHECKPOINT_DIR", "")


class TestSaveDisabledByDefault:
    def test_no_op_when_resume_run_id_unset(self, tmp_path, monkeypatch):
        monkeypatch.setattr(server_module, "RESUME_CHECKPOINT_DIR", str(tmp_path))
        params = ndarrays_to_parameters([np.zeros(3, dtype=np.float32)])

        server_module._save_server_checkpoint_if_resume_enabled(1, params)

        assert list(tmp_path.iterdir()) == []

    def test_load_returns_none_when_resume_run_id_unset(self, tmp_path, monkeypatch):
        monkeypatch.setattr(server_module, "RESUME_CHECKPOINT_DIR", str(tmp_path))
        assert server_module._load_initial_parameters_if_resuming() is None


class TestSaveAndLoadRoundTrip:
    def test_save_then_load_reproduces_parameters(self, tmp_path, monkeypatch):
        monkeypatch.setattr(server_module, "RESUME_RUN_ID", "r")
        monkeypatch.setattr(server_module, "RESUME_CHECKPOINT_DIR", str(tmp_path))

        original = [
            np.random.randn(3, 3).astype(np.float32),
            np.random.randn(3).astype(np.float32),
        ]
        server_module._save_server_checkpoint_if_resume_enabled(
            3, ndarrays_to_parameters(original)
        )

        loaded = server_module._load_initial_parameters_if_resuming()
        assert loaded is not None
        for orig, restored in zip(original, parameters_to_ndarrays(loaded)):
            np.testing.assert_array_equal(orig, restored)

    def test_none_aggregated_parameters_is_a_no_op(self, tmp_path, monkeypatch):
        # aggregate_fit returns (None, {}) on an all-NaN round -- must not crash.
        monkeypatch.setattr(server_module, "RESUME_RUN_ID", "r")
        monkeypatch.setattr(server_module, "RESUME_CHECKPOINT_DIR", str(tmp_path))

        server_module._save_server_checkpoint_if_resume_enabled(1, None)

        assert server_module._load_initial_parameters_if_resuming() is None

    def test_load_returns_none_before_any_save(self, tmp_path, monkeypatch):
        monkeypatch.setattr(server_module, "RESUME_RUN_ID", "never_saved")
        monkeypatch.setattr(server_module, "RESUME_CHECKPOINT_DIR", str(tmp_path))
        assert server_module._load_initial_parameters_if_resuming() is None
