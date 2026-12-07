#!/usr/bin/env bash
set -euo pipefail
# run_stage.sh <stage> <regime> <seed>
#
# One bayesian-lora run: FL server + 5 silos, PubMedBERT/ICD-10 top-50, 20 rounds.
# <stage>  = configs/<stage>.yaml (e0, e1_b64, e1_b128, e2, e3, e4_ivon, e4_counts, e5)
# <regime> = configs/regimes.yaml key (legacy_parity, eps6.7, eps2.42)
# sigma is calibrated by `bayesian-lora-plan` so the silo-mean epsilon hits the regime.
#
# Assumes the FHIR R4 server + ETL data load are ALREADY running (repo root
# `make up-infra` / `run_nodocker.sh`), exactly like adaptive-clipping.

if [[ $# -ne 3 ]]; then
    echo "Usage: $0 <stage> <regime> <seed>" >&2
    exit 1
fi
STAGE="$1"; REGIME="$2"; SEED="$3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$EXP_ROOT/../.." && pwd)"
LOGS_DIR="$EXP_ROOT/logs"
PORT="${BLORA_PORT:-9096}"

log() { echo "[$(date -u +%FT%TZ)] $*"; }

cd "$EXP_ROOT"
PLAN="$(uv run bayesian-lora-plan --stage "$STAGE" --regime "$REGIME" --seed "$SEED")"
eval "$PLAN"
TAG="$BLORA_EXPERIMENT_TAG"

DONE=true
for i in 0 1 2 3 4; do
    [[ -f "$LOGS_DIR/$TAG/$i/round_$(printf %03d "$FL_NUM_ROUNDS").jsonl" ]] || DONE=false
done
if [[ "$DONE" == "true" ]]; then
    log "[$TAG] already complete — skipping."
    exit 0
fi

export BLORA_LOGS_DIR="$LOGS_DIR"
export FHIR_SERVER_URL="${FHIR_SERVER_URL:-http://localhost:8080/fhir}"
# 9091 is squatted by the host-network fl_server container; 9095 by adaptive-clipping.
export FL_SERVER_ADDRESS="localhost:$PORT"
export BERT_LABEL_INDEX_PATH="${BERT_LABEL_INDEX_PATH:-$REPO_ROOT/etl_worker/data/label_index.json}"
export GPU_LOCK_PATH="${GPU_LOCK_PATH:-/tmp/bayesian_lora_gpu.lock}"
export CC="${CC:-/usr/bin/gcc-12}"

mkdir -p "$LOGS_DIR"
printf '%s\n' "$PLAN" > "$LOGS_DIR/${TAG}_plan.env"
log "[$TAG] sigma=$FL_NOISE_MULTIPLIER target_eps=$BLORA_TARGET_EPSILON expected_eps=$BLORA_EXPECTED_EPSILON"

(cd "$REPO_ROOT" && uv run python scripts/preflight_check.py) || { log "[$TAG] preflight FAILED — aborting."; exit 1; }

pkill -f "bayesian-lora-server" 2>/dev/null || true
sleep 1
START=$(date +%s)
nohup uv run bayesian-lora-server > "$LOGS_DIR/${TAG}_server.log" 2>&1 &
SERVER_PID=$!

tries=0
until python3 -c "import socket; s=socket.create_connection(('localhost',$PORT),2);s.close()" 2>/dev/null; do
    sleep 3
    tries=$((tries + 1))
    if [[ $tries -gt 40 ]]; then
        log "[$TAG] ERROR: server failed to start. Check $LOGS_DIR/${TAG}_server.log"
        kill "$SERVER_PID" 2>/dev/null || true
        exit 1
    fi
done
log "[$TAG] server ready (pid=$SERVER_PID)"

pids=()
for i in 0 1 2 3 4; do
    ETL_PARTITION_ID="$i" uv run bayesian-lora-client > "$LOGS_DIR/${TAG}_silo${i}.log" 2>&1 &
    pids+=($!)
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=$((failed + 1))
done
kill "$SERVER_PID" 2>/dev/null || true
wait "$SERVER_PID" 2>/dev/null || true

log "[$TAG] finished — $(( $(date +%s) - START ))s — ${failed} silo(s) failed"
[[ $failed -eq 0 ]]
