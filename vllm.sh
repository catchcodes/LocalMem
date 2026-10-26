#!/bin/bash
# Optional convenience launcher: start one OpenAI-compatible vLLM server and
# point the LoCoMo/LongMemEval test scripts at it.
#
# Nothing here is required for the core inference pipeline. The test scripts
# themselves never start or stop model services; they only talk to whatever
# OpenAI-compatible endpoint you pass them. Replace the placeholders below with
# your own model paths (or export the variables before running this script),
# and activate the Python environment that has vllm installed.
#
# Usage:
#   export VLLM_MODEL=/path/to/your/chat/model            # required
#   export VLLM_PYTHON_ENV=/path/to/serving/env           # optional (conda env)
#   bash vllm.sh
#
# Any other environment variable (e.g. TIKTOKEN_CACHE_DIR) is inherited by the
# vLLM process unchanged.
#
# This script only signals the PID it started itself; it never calls pkill or
# touches unrelated processes.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
cd "$SCRIPT_DIR"

if [[ -z "${VLLM_MODEL:-}" ]]; then
    echo "Set VLLM_MODEL to the chat model directory you want to serve." >&2
    exit 1
fi

VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_SERVED_MODEL_NAME="${VLLM_SERVED_MODEL_NAME:-Qwen3.5}"
VLLM_GPU_ID="${VLLM_GPU_ID:-0}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-16384}"
VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.6}"
VLLM_READY_TIMEOUT="${VLLM_READY_TIMEOUT:-3600}"
RUN_EVAL="${RUN_EVAL:-1}"

if [[ -n "${VLLM_PYTHON_ENV:-}" ]]; then
    # shellcheck disable=SC1091
    source "$(conda info --base 2>/dev/null || echo /opt/conda)/etc/profile.d/conda.sh"
    conda activate "$VLLM_PYTHON_ENV"
fi

mkdir -p "${SCRIPT_DIR}/logs"
LOG_FILE="${VLLM_LOG_FILE:-${SCRIPT_DIR}/logs/vllm_server.log}"

CUDA_VISIBLE_DEVICES="$VLLM_GPU_ID" vllm serve "$VLLM_MODEL" \
    --tensor-parallel-size "${VLLM_TENSOR_PARALLEL_SIZE:-1}" \
    --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
    --max-model-len "$VLLM_MAX_MODEL_LEN" \
    --port "$VLLM_PORT" \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --language-model-only \
    --seed 42 \
    --override-generation-config '{"temperature": 0.0, "top_p": 1.0}' \
    --served-model-name "$VLLM_SERVED_MODEL_NAME" \
    > "$LOG_FILE" 2>&1 &
VLLM_PID=$!

cleanup() {
    if kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[vllm.sh] stopping vLLM (pid ${VLLM_PID})"
        kill "$VLLM_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

echo "Waiting for vLLM on port ${VLLM_PORT} (log: ${LOG_FILE})..."
elapsed=0
while ! curl -sf -m 5 "http://localhost:${VLLM_PORT}/v1/models" 2>/dev/null | grep -q "$VLLM_SERVED_MODEL_NAME"; do
    if (( elapsed >= VLLM_READY_TIMEOUT )); then
        echo "[FATAL] vLLM was not ready within ${VLLM_READY_TIMEOUT}s; see ${LOG_FILE}" >&2
        exit 1
    fi
    sleep 5
    elapsed=$((elapsed + 5))
done
echo "  [OK] vLLM ready on port ${VLLM_PORT} (${elapsed}s)"

if [[ "$RUN_EVAL" != "1" ]]; then
    echo "RUN_EVAL=${RUN_EVAL}; leaving vLLM running and exiting."
    trap - EXIT
    wait "$VLLM_PID"
fi

BASE_URL="http://localhost:${VLLM_PORT}/v1"

python scripts/test_locomo10.py \
    --route-mode "tier" \
    --openai-base-url "$BASE_URL" \
    --memory-builder-openai-base-url "$BASE_URL" \
    --retrieval-judge-openai-base-url "$BASE_URL" \
    --retrieval-openai-base-url "$BASE_URL" \
    --lancedb-path "lancedb/debug" \
    --save-dir "outputs/debug"

python scripts/test_long_mem_eval.py \
    --route-mode "tier" \
    --openai-base-url "$BASE_URL" \
    --memory-builder-openai-base-url "$BASE_URL" \
    --retrieval-judge-openai-base-url "$BASE_URL" \
    --retrieval-openai-base-url "$BASE_URL" \
    --lancedb-path "lancedb/debug_lme" \
    --save-dir "outputs/debug_lme"
