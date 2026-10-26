#!/bin/bash
# Start the training-side embedding service as two single-GPU vLLM instances
# (ports 5000/5001 by default). GRPO/OPD wait on exactly these consecutive
# ports via LOCALMEM_EMBEDDING_BASE_PORT.
#
# Usage:
#   export LOCALMEM_EMBEDDING_MODEL_PATH=/path/to/embedding/model  # required
#   bash training/embedding.sh
#
# Optional overrides:
#   LOCALMEM_EMBEDDING_GPUS        (default "4 5")
#   LOCALMEM_EMBEDDING_BASE_PORT   (default 5000)
#   LOCALMEM_EMBEDDING_SERVED_NAME (default Qwen3-Embedding-0.6B)
#   LOCALMEM_LOG_DIR               (default <repo>/logs/vllm)
#   LOCALMEM_EMBEDDING_PYTHON_ENV  (optional conda env to activate first)
#
# The model path defaults to <repo>/pretrained/Qwen3-Embedding-0.6B, which is
# resolved relative to this script, so the launcher works from any CWD.
set -uo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." &>/dev/null && pwd)"

MODEL_PATH="${LOCALMEM_EMBEDDING_MODEL_PATH:-${REPO_ROOT}/pretrained/Qwen3-Embedding-0.6B}"
if [[ ! -e "$MODEL_PATH" ]]; then
    echo "Embedding model path does not exist: $MODEL_PATH" >&2
    echo "Set LOCALMEM_EMBEDDING_MODEL_PATH to your local embedding model." >&2
    exit 1
fi

LOG_DIR="${LOCALMEM_LOG_DIR:-${REPO_ROOT}/logs/vllm}"
BASE_PORT="${LOCALMEM_EMBEDDING_BASE_PORT:-5000}"
SERVED_NAME="${LOCALMEM_EMBEDDING_SERVED_NAME:-Qwen3-Embedding-0.6B}"

if [[ -n "${LOCALMEM_EMBEDDING_PYTHON_ENV:-}" ]]; then
    # shellcheck disable=SC1091
    source "$(conda info --base 2>/dev/null || echo /opt/conda)/etc/profile.d/conda.sh"
    conda activate "$LOCALMEM_EMBEDDING_PYTHON_ENV"
fi

mkdir -p "$LOG_DIR"

read -r -a GPUS <<<"${LOCALMEM_EMBEDDING_GPUS:-4 5}"
index=0
for gpu in "${GPUS[@]}"; do
    port=$((BASE_PORT + index))
    echo "Starting embedding instance: GPU ${gpu}, port ${port}"
    CUDA_VISIBLE_DEVICES="$gpu" vllm serve "$MODEL_PATH" \
        --runner pooling \
        --port "$port" \
        --gpu-memory-utilization "${LOCALMEM_EMBEDDING_GPU_MEMORY_UTILIZATION:-0.15}" \
        --max-num-seqs 64 \
        --max-model-len 8192 \
        --enable-prefix-caching \
        --served-model-name "$SERVED_NAME" \
        > "$LOG_DIR/embedding_${index}.log" 2>&1 &
    index=$((index + 1))
done

echo "Started ${#GPUS[@]} embedding instance(s) on ports ${BASE_PORT}..$((BASE_PORT + ${#GPUS[@]} - 1))."
echo "Logs: ${LOG_DIR}"
