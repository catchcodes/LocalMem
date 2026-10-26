#!/bin/bash
# Start the OpenAI-compatible judge/answer LLM as one single-GPU vLLM instance
# per GPU (needed because GRPO/OPD wait on consecutive ports).
#
# Usage:
#   export LOCALMEM_JUDGE_MODEL_PATH=/path/to/your/chat/model   # required
#   bash training/qwen_35b.sh
#
# Optional overrides:
#   LOCALMEM_JUDGE_GPUS       (default "6 7")
#   LOCALMEM_LLM_BASE_PORT    (default 6000)
#   LOCALMEM_JUDGE_SERVED_NAME (default Qwen3.5)
#   LOCALMEM_LOG_DIR          (default <repo>/logs/vllm)
#   LOCALMEM_JUDGE_PYTHON_ENV (optional conda env to activate first)
#
# This script only starts the instances; it never kills unrelated processes.
set -uo pipefail

MODEL_PATH="${LOCALMEM_JUDGE_MODEL_PATH:-}"
if [[ -z "$MODEL_PATH" ]]; then
    echo "Set LOCALMEM_JUDGE_MODEL_PATH to the judge/answer model directory." >&2
    exit 1
fi
if [[ ! -e "$MODEL_PATH" ]]; then
    echo "Judge model path does not exist: $MODEL_PATH" >&2
    exit 1
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"
LOG_DIR="${LOCALMEM_LOG_DIR:-${REPO_ROOT}/logs/vllm}"
BASE_PORT="${LOCALMEM_LLM_BASE_PORT:-6000}"
SERVED_NAME="${LOCALMEM_JUDGE_SERVED_NAME:-Qwen3.5}"

if [[ -n "${LOCALMEM_JUDGE_PYTHON_ENV:-}" ]]; then
    # shellcheck disable=SC1091
    source "$(conda info --base 2>/dev/null || echo /opt/conda)/etc/profile.d/conda.sh"
    conda activate "$LOCALMEM_JUDGE_PYTHON_ENV"
fi

mkdir -p "$LOG_DIR"

launch_single_gpu_instance() {
    local gpu_id=$1
    local port=$2
    local log_name=$3

    echo "Starting judge instance: GPU ${gpu_id}, port ${port}"

    CUDA_VISIBLE_DEVICES="$gpu_id" vllm serve "$MODEL_PATH" \
        --default-chat-template-kwargs '{"enable_thinking": false}' \
        --language-model-only \
        --enable-prefix-caching \
        --enable-chunked-prefill \
        --tensor-parallel-size 1 \
        --port "$port" \
        --max-model-len "${LOCALMEM_JUDGE_MAX_MODEL_LEN:-16384}" \
        --gpu-memory-utilization "${LOCALMEM_JUDGE_GPU_MEMORY_UTILIZATION:-0.9}" \
        --served-model-name "$SERVED_NAME" \
        --seed 42 \
        --override-generation-config '{"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 2048}' \
        > "$LOG_DIR/$log_name" 2>&1 &

    sleep 3
}

read -r -a GPUS <<<"${LOCALMEM_JUDGE_GPUS:-6 7}"
index=0
for gpu in "${GPUS[@]}"; do
    launch_single_gpu_instance "$gpu" "$((BASE_PORT + index))" "qwen_judge_gpu${gpu}.log"
    index=$((index + 1))
done

echo "Started ${#GPUS[@]} judge instance(s) on ports ${BASE_PORT}..$((BASE_PORT + ${#GPUS[@]} - 1))."
echo "Logs: ${LOG_DIR}"
