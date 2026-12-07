"""Round-boundary checkpoint/resume for FL client and server processes.

Scope, deliberately narrow given what actually persists across FL rounds
in this codebase:

- **Global LoRA weights** (server-side): the one piece of state that must
  survive a restart to avoid retraining from scratch. Checkpointed by the
  server after each round's aggregation.
- **Cumulative DP-SGD step count** (client-side, one per silo): the only
  input `ai_client.fl_client._compute_cumulative_epsilon` needs besides the
  fixed (sigma, sample_rate, delta) -- it creates a fresh
  `opacus.accountants.RDPAccountant`, steps it `total_steps` times, and
  reads `get_epsilon()` on every call (see fl_client.py:521-539). There is
  no persistent accountant *object* whose internal state would need
  serializing -- checkpointing the integer step count is sufficient and
  exact.
- **Round index, seed, and the per-silo `n` actually used** -- metadata
  needed to know where a run left off and which train-split size its
  epsilon was computed against (the per-silo `n` travels with the run
  rather than being assumed).

What is deliberately **not** checkpointed, because it does not persist
across round boundaries in this codebase's architecture:

- **AdamW optimizer state**: `model_setup_bert.train_bert_one_round`
  constructs a fresh `AdamW` every round (model_setup_bert.py:473) --
  there is no momentum/state to carry across a round boundary in the first
  place, checkpointed or not.
- **RNG state for DP subsampling**: intentionally re-seeded from OS entropy
  every round by design (model_setup_bert.py:450, model_setup.py:540,
  both with the same "no fixed seed so RDP amplification-by-subsampling
  holds" rationale in-code). This is a repo-wide, deliberate privacy
  design choice this module does not override, so a resumed run is
  statistically, not bitwise, identical to an uninterrupted one.

All writes are atomic (write to a `.tmp` sibling, then `os.replace`), so a
crash mid-write cannot leave a corrupt checkpoint that `load_*` would read.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_bytes(data)
    os.replace(tmp_path, path)  # atomic on POSIX, same filesystem


@dataclass(frozen=True)
class ClientCheckpoint:
    """One silo's resumable state, written after each completed round."""

    run_id: str
    partition_id: int
    round_completed: int
    dp_total_steps: int
    dp_noise_multiplier: float
    dp_sample_rate: float
    dp_target_delta: float
    seed: int
    n_local: int


def client_checkpoint_path(
    checkpoint_dir: Path, run_id: str, partition_id: int
) -> Path:
    return checkpoint_dir / f"{run_id}_silo{partition_id}_client.json"


def save_client_checkpoint(checkpoint_dir: Path, checkpoint: ClientCheckpoint) -> Path:
    path = client_checkpoint_path(
        checkpoint_dir, checkpoint.run_id, checkpoint.partition_id
    )
    _atomic_write_bytes(path, json.dumps(asdict(checkpoint), indent=2).encode())
    return path


def load_client_checkpoint(
    checkpoint_dir: Path, run_id: str, partition_id: int
) -> ClientCheckpoint | None:
    path = client_checkpoint_path(checkpoint_dir, run_id, partition_id)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return ClientCheckpoint(**data)


@dataclass(frozen=True)
class ServerCheckpoint:
    """The server's resumable state: which round finished and the
    aggregated global parameters as of that round."""

    run_id: str
    round_completed: int
    num_rounds: int


def server_checkpoint_paths(checkpoint_dir: Path, run_id: str) -> tuple[Path, Path]:
    """(metadata_json_path, parameters_npz_path)."""
    return (
        checkpoint_dir / f"{run_id}_server.json",
        checkpoint_dir / f"{run_id}_server_params.npz",
    )


def save_server_checkpoint(
    checkpoint_dir: Path,
    checkpoint: ServerCheckpoint,
    parameters: list[np.ndarray],
) -> tuple[Path, Path]:
    meta_path, params_path = server_checkpoint_paths(checkpoint_dir, checkpoint.run_id)
    # Parameters written first (to a temp name), then the metadata file that
    # points at them -- a reader that finds the metadata file can trust the
    # params file it names is complete.
    tmp_params_path = params_path.with_suffix(params_path.suffix + ".tmp")
    tmp_params_path.parent.mkdir(parents=True, exist_ok=True)
    # np.savez appends ".npz" to string/path targets that don't already end
    # in it -- passing an open file object instead writes exactly the bytes
    # requested, with no filename mangling, so the rename below is exact.
    with open(tmp_params_path, "wb") as f:
        np.savez(f, *parameters)
    os.replace(tmp_params_path, params_path)
    _atomic_write_bytes(meta_path, json.dumps(asdict(checkpoint), indent=2).encode())
    return meta_path, params_path


def load_server_checkpoint(
    checkpoint_dir: Path, run_id: str
) -> tuple[ServerCheckpoint, list[np.ndarray]] | None:
    meta_path, params_path = server_checkpoint_paths(checkpoint_dir, run_id)
    if not meta_path.exists() or not params_path.exists():
        return None
    meta = ServerCheckpoint(**json.loads(meta_path.read_text()))
    with np.load(params_path) as npz:
        parameters = [npz[key] for key in sorted(npz.files, key=lambda k: int(k[4:]))]
    return meta, parameters


def stop_requested(run_dir: Path) -> bool:
    """True if a `STOP` sentinel file exists in `run_dir`.

    Callers check this at round boundaries (after a round's checkpoint is
    saved, before starting the next one) and exit cleanly if it is set --
    never mid-round, so there is never a partially-trained round to reason
    about on resume.
    """
    return (run_dir / "STOP").exists()
