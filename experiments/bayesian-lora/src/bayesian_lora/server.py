"""
server.py
---------
Flower server for bayesian-lora: PrecisionWeightedFedProx plus per-round,
per-silo JSONL logs (fit + evaluate metrics merged) under
``$BLORA_LOGS_DIR/$BLORA_EXPERIMENT_TAG/<silo>/round_XXX.jsonl``.

Environment variables (beyond fl_server.server's FL_*):
    BLORA_LORA_AGG      uniform | coord_precision          (default: uniform)
    BLORA_HEAD_AGG      uniform | class_precision | dp_counts (default: uniform)
    BLORA_IVON_WD       prior precision added to h before weighting (default: 1e-4)
    BLORA_COUNTS_FLOOR  minimum per-class weight in dp_counts mode (default: 1.0)
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from bayesian_lora.aggregation import PrecisionWeightedFedProx
from flwr.server import ServerConfig, start_server

from fl_server.server import (
    FRACTION_EVAL,
    FRACTION_FIT,
    MIN_CLIENTS,
    NUM_EPOCHS,
    NUM_ROUNDS,
    PROXIMAL_MU,
    ROUND_TIMEOUT,
    SERVER_ADDRESS,
    aggregate_eval_metrics,
    aggregate_fit_metrics,
    make_eval_config_fn,
    make_fit_config_fn,
)

log = logging.getLogger(__name__)

_EXPERIMENT_TAG = os.getenv("BLORA_EXPERIMENT_TAG", "bayesian_lora_run")
_LOGS_DIR = Path(os.getenv("BLORA_LOGS_DIR", "logs"))
_LORA_AGG = os.getenv("BLORA_LORA_AGG", "uniform").lower()
_HEAD_AGG = os.getenv("BLORA_HEAD_AGG", "uniform").lower()
_PRIOR = float(os.getenv("BLORA_IVON_WD", "1e-4"))
_COUNTS_FLOOR = float(os.getenv("BLORA_COUNTS_FLOOR", "1.0"))

_fit_buffer: dict[tuple[int, int], dict] = {}


def _numeric(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}


def buffer_fit_metrics(metrics: list[tuple[int, dict]]) -> dict:
    for _n, m in metrics:
        _fit_buffer[(int(m.get("server_round", 0)), int(m.get("partition_id", -1)))] = (
            dict(m)
        )
    return aggregate_fit_metrics([(n, _numeric(m)) for n, m in metrics])


def flush_eval_metrics(
    metrics: list[tuple[int, dict]], logs_dir: Path | None = None
) -> dict:
    root = (logs_dir or _LOGS_DIR) / _EXPERIMENT_TAG
    for _n, m in metrics:
        server_round = int(m.get("server_round", 0))
        silo = int(m.get("partition_id", -1))
        record = {
            "round": server_round,
            "silo_id": silo,
            "lora_agg": _LORA_AGG,
            "head_agg": _HEAD_AGG,
            "fit": _fit_buffer.pop((server_round, silo), {}),
            "eval": dict(m),
        }
        out = root / str(silo)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"round_{server_round:03d}.jsonl").write_text(json.dumps(record) + "\n")
    return aggregate_eval_metrics([(n, _numeric(m)) for n, m in metrics])


def build_strategy(
    lora_mode: str = _LORA_AGG,
    head_mode: str = _HEAD_AGG,
    min_clients: int = MIN_CLIENTS,
) -> PrecisionWeightedFedProx:
    return PrecisionWeightedFedProx(
        lora_mode=lora_mode,
        head_mode=head_mode,
        precision_prior=_PRIOR,
        counts_floor=_COUNTS_FLOOR,
        proximal_mu=PROXIMAL_MU,
        fraction_fit=FRACTION_FIT,
        fraction_evaluate=FRACTION_EVAL,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        on_fit_config_fn=make_fit_config_fn(PROXIMAL_MU, NUM_EPOCHS),
        on_evaluate_config_fn=make_eval_config_fn(),
        fit_metrics_aggregation_fn=buffer_fit_metrics,
        evaluate_metrics_aggregation_fn=flush_eval_metrics,
        accept_failures=True,
    )


def main() -> None:
    """Legacy ``start_server`` entry point for the bayesian-lora experiment."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    log.info(
        "=== bayesian-lora server | rounds=%d | min_clients=%d | lora=%s | head=%s | tag=%s ===",
        NUM_ROUNDS,
        MIN_CLIENTS,
        _LORA_AGG,
        _HEAD_AGG,
        _EXPERIMENT_TAG,
    )
    start_server(
        server_address=SERVER_ADDRESS,
        config=ServerConfig(num_rounds=NUM_ROUNDS, round_timeout=ROUND_TIMEOUT),
        strategy=build_strategy(),
        grpc_max_message_length=512 * 1024 * 1024,
    )


if __name__ == "__main__":
    main()
