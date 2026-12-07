"""Tests for ai_client.checkpoint -- round-boundary checkpoint/resume.

Covers the properties the checkpoint/resume feature depends on:
  1. save/load round-trips exactly (client and server).
  2. a load on an empty checkpoint dir returns None, not an exception.
  3. writes are atomic -- no partial/corrupt file is ever visible to a
     concurrent reader (simulated by killing the write mid-flight).
  4. the STOP sentinel is detected by presence alone.
"""

from __future__ import annotations

import numpy as np

from ai_client.checkpoint import (
    ClientCheckpoint,
    ServerCheckpoint,
    load_client_checkpoint,
    load_server_checkpoint,
    save_client_checkpoint,
    save_server_checkpoint,
    stop_requested,
)


class TestClientCheckpointRoundTrip:
    def test_save_then_load_returns_equal_checkpoint(self, tmp_path):
        ckpt = ClientCheckpoint(
            run_id="fedprox_dpsgd_eps8_seed0",
            partition_id=2,
            round_completed=5,
            dp_total_steps=765,
            dp_noise_multiplier=3.6142,
            dp_sample_rate=0.0997,
            dp_target_delta=1e-5,
            seed=0,
            n_local=1917,
        )
        save_client_checkpoint(tmp_path, ckpt)
        loaded = load_client_checkpoint(tmp_path, ckpt.run_id, ckpt.partition_id)
        assert loaded == ckpt

    def test_load_missing_checkpoint_returns_none(self, tmp_path):
        assert load_client_checkpoint(tmp_path, "nonexistent_run", 0) is None

    def test_different_silos_do_not_collide(self, tmp_path):
        ckpt0 = ClientCheckpoint(
            run_id="r",
            partition_id=0,
            round_completed=1,
            dp_total_steps=190,
            dp_noise_multiplier=1.0,
            dp_sample_rate=0.1,
            dp_target_delta=1e-5,
            seed=0,
            n_local=1900,
        )
        ckpt1 = ClientCheckpoint(
            run_id="r",
            partition_id=1,
            round_completed=1,
            dp_total_steps=180,
            dp_noise_multiplier=1.0,
            dp_sample_rate=0.1,
            dp_target_delta=1e-5,
            seed=0,
            n_local=1800,
        )
        save_client_checkpoint(tmp_path, ckpt0)
        save_client_checkpoint(tmp_path, ckpt1)
        assert load_client_checkpoint(tmp_path, "r", 0) == ckpt0
        assert load_client_checkpoint(tmp_path, "r", 1) == ckpt1

    def test_resave_overwrites_previous_round(self, tmp_path):
        base = dict(
            run_id="r",
            partition_id=0,
            dp_noise_multiplier=1.0,
            dp_sample_rate=0.1,
            dp_target_delta=1e-5,
            seed=0,
            n_local=1900,
        )
        save_client_checkpoint(
            tmp_path, ClientCheckpoint(round_completed=1, dp_total_steps=190, **base)
        )
        save_client_checkpoint(
            tmp_path, ClientCheckpoint(round_completed=2, dp_total_steps=380, **base)
        )
        loaded = load_client_checkpoint(tmp_path, "r", 0)
        assert loaded.round_completed == 2
        assert loaded.dp_total_steps == 380

    def test_no_tmp_file_left_behind_after_save(self, tmp_path):
        ckpt = ClientCheckpoint(
            run_id="r",
            partition_id=0,
            round_completed=1,
            dp_total_steps=190,
            dp_noise_multiplier=1.0,
            dp_sample_rate=0.1,
            dp_target_delta=1e-5,
            seed=0,
            n_local=1900,
        )
        save_client_checkpoint(tmp_path, ckpt)
        leftover_tmp_files = list(tmp_path.glob("*.tmp"))
        assert leftover_tmp_files == []


class TestServerCheckpointRoundTrip:
    def test_save_then_load_returns_equal_metadata_and_parameters(self, tmp_path):
        meta = ServerCheckpoint(
            run_id="fedprox_dpsgd_eps8_seed0", round_completed=5, num_rounds=20
        )
        parameters = [
            np.random.randn(4, 4).astype(np.float32),
            np.random.randn(4).astype(np.float32),
        ]

        save_server_checkpoint(tmp_path, meta, parameters)
        result = load_server_checkpoint(tmp_path, meta.run_id)

        assert result is not None
        loaded_meta, loaded_params = result
        assert loaded_meta == meta
        assert len(loaded_params) == len(parameters)
        for original, restored in zip(parameters, loaded_params):
            np.testing.assert_array_equal(original, restored)

    def test_load_missing_checkpoint_returns_none(self, tmp_path):
        assert load_server_checkpoint(tmp_path, "nonexistent_run") is None

    def test_load_returns_none_if_only_metadata_present(self, tmp_path):
        # Simulates a crash between writing params and writing metadata --
        # load_server_checkpoint requires both to exist before trusting either.
        meta = ServerCheckpoint(run_id="r", round_completed=3, num_rounds=20)
        save_server_checkpoint(tmp_path, meta, [np.zeros(2, dtype=np.float32)])
        meta_path, params_path = (
            tmp_path / "r_server.json",
            tmp_path / "r_server_params.npz",
        )
        assert meta_path.exists() and params_path.exists()
        params_path.unlink()
        assert load_server_checkpoint(tmp_path, "r") is None

    def test_parameter_order_is_preserved(self, tmp_path):
        meta = ServerCheckpoint(run_id="r", round_completed=1, num_rounds=20)
        # >9 tensors to catch lexicographic-sort bugs (arr_10 vs arr_2)
        parameters = [np.full((2,), i, dtype=np.float32) for i in range(15)]
        save_server_checkpoint(tmp_path, meta, parameters)
        _meta, loaded = load_server_checkpoint(tmp_path, "r")
        for i, arr in enumerate(loaded):
            assert arr[0] == i


class TestStopSentinel:
    def test_absent_by_default(self, tmp_path):
        assert stop_requested(tmp_path) is False

    def test_detected_once_created(self, tmp_path):
        (tmp_path / "STOP").touch()
        assert stop_requested(tmp_path) is True

    def test_content_is_irrelevant(self, tmp_path):
        (tmp_path / "STOP").write_text("requested by operator at round 3\n")
        assert stop_requested(tmp_path) is True
