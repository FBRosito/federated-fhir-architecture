"""Resolve (stage, regime, seed) into shell ``export`` lines, calibrating the
DP-SGD noise multiplier so the silo-mean Poisson epsilon hits the regime's
target (including the one-shot label-count release when the stage uses it).

    eval "$(uv run bayesian-lora-plan --stage e3 --regime eps2.42 --seed 0)"
"""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path
from typing import Any

import yaml
from bayesian_lora.accounting import (
    calibrate_sigma,
    legacy_epsilon,
    nominal_three_way_sizes,
    silo_mean_poisson_epsilon,
)

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def _load(name: str, config_dir: Path) -> dict[str, Any]:
    with open(config_dir / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def releases_counts(env: dict[str, Any]) -> bool:
    return (
        env.get("BLORA_HEAD_AGG") == "dp_counts"
        or env.get("BLORA_PRIOR") == "dp_histogram"
    )


def resolve(
    stage: str, regime: str, seed: int, config_dir: Path = CONFIG_DIR
) -> dict[str, str]:
    common = _load("common", config_dir)
    stage_cfg = _load(stage, config_dir)
    regimes = _load("regimes", config_dir)
    if regime not in stage_cfg["regimes"]:
        raise ValueError(
            f"stage {stage} does not run regime {regime} (allowed: {stage_cfg['regimes']})"
        )

    env: dict[str, Any] = {**common["env"], **stage_cfg["env"]}
    rounds = int(env["FL_NUM_ROUNDS"])
    delta = float(env["FL_TARGET_DELTA"])
    target = regimes[regime]["target"]
    target_eps = (
        legacy_epsilon(rounds=rounds, delta=delta)
        if target == "legacy"
        else float(target)
    )

    if "fixed_sigma" in stage_cfg:
        sigma = float(stage_cfg["fixed_sigma"])
        expected = legacy_epsilon(sigma=sigma, rounds=rounds, delta=delta)
    else:
        sizes = nominal_three_way_sizes()
        batch = int(env["BLORA_BATCH_SIZE"])
        epochs = float(env["BLORA_EPOCHS_PER_ROUND"])
        sigma_counts = (
            float(env["BLORA_COUNTS_SIGMA"]) if releases_counts(env) else None
        )
        sigma = calibrate_sigma(
            target_eps, sizes, batch, rounds, epochs, delta, sigma_counts
        )
        expected = silo_mean_poisson_epsilon(
            sizes, batch, sigma, rounds, epochs, delta, sigma_counts
        )

    env.update(
        FL_NOISE_MULTIPLIER=f"{sigma:.6f}",
        FL_SEED=seed,
        BLORA_STAGE=stage,
        BLORA_REGIME=regime,
        BLORA_TARGET_EPSILON=f"{target_eps:.4f}",
        BLORA_EXPECTED_EPSILON=f"{expected:.4f}",
        BLORA_EXPERIMENT_TAG=f"{stage}_{regime}_seed{seed}",
    )
    return {k: str(v) for k, v in env.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--regime", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    args = parser.parse_args()
    for k, v in resolve(args.stage, args.regime, args.seed, args.config_dir).items():
        print(f"export {k}={shlex.quote(v)}")


if __name__ == "__main__":
    main()
