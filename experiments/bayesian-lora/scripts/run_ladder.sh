#!/usr/bin/env bash
set -uo pipefail
# run_ladder.sh [stages...]
#
# Runs the E0 -> E5 ablation ladder: every stage x every regime it declares x
# every seed in configs/common.yaml (10). Idempotent (completed runs are
# skipped) and keeps going past individual failures.
#   STAGES default: e0 e1_b64 e1_b128 e2 e3 e4_ivon e4_counts e5
#   SEEDS / REGIMES env vars restrict the matrix, e.g.
#   SEEDS="0 1 2" REGIMES="eps2.42" bash scripts/run_ladder.sh e1_b64 e3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$EXP_ROOT"

STAGES=("$@")
[[ ${#STAGES[@]} -eq 0 ]] && STAGES=(e0 e1_b64 e1_b128 e2 e3 e4_ivon e4_counts e5)
SEEDS="${SEEDS:-$(uv run python -c 'import yaml;print(*yaml.safe_load(open("configs/common.yaml"))["seeds"])')}"

total=0; failed=0
for stage in "${STAGES[@]}"; do
    stage_regimes="$(uv run python -c "import yaml;print(*yaml.safe_load(open('configs/$stage.yaml'))['regimes'])")"
    for regime in $stage_regimes; do
        if [[ -n "${REGIMES:-}" && " $REGIMES " != *" $regime "* ]]; then
            continue
        fi
        for seed in $SEEDS; do
            total=$((total + 1))
            bash "$SCRIPT_DIR/run_stage.sh" "$stage" "$regime" "$seed" || failed=$((failed + 1))
        done
    done
done
echo "ladder done: $total runs, $failed failed"
[[ $failed -eq 0 ]]
