#!/bin/bash
set -eo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

require_command nvidia-smi
require_command ray
require_command python3

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TRAINING_GPUS="${LOCALMEM_TRAINING_GPUS:-8}"
require_gpu_count "$TRAINING_GPUS"

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | { grep -o "NV[0-9][0-9]*" || true; } | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

source "${SLIME_DIR}/scripts/models/qwen3.5-4B.sh"

EXP_NAME="${LOCALMEM_SFT_EXP_NAME:-Qwen3.5-4B-builder-sft-dsv4pro-clean-debug}"

HF_CHECKPOINT="${LOCALMEM_SFT_HF_CHECKPOINT:-${LOCALMEM_DIR}/pretrained/Qwen3.5-4B/}"
REF_CHECKPOINT="${LOCALMEM_SFT_REF_CHECKPOINT:-${LOCALMEM_DIR}/pretrained/Qwen3.5-4B_torch_dist/}"
SFT_DATASET="${LOCALMEM_SFT_DATASET:-${LOCALMEM_DIR}/datasets/simplemem_memory_builder_sft_dsv4pro_all_clean.parquet}"
require_path "$HF_CHECKPOINT"
require_path "$REF_CHECKPOINT"
require_path "$SFT_DATASET"

CKPT_ARGS=(
    --hf-checkpoint "$HF_CHECKPOINT"
    --ref-load "$REF_CHECKPOINT"
    --save "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}/"
    --save-interval 50
)

mkdir -p "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}"
cp "${LOCALMEM_DIR}/training/localmem_sft.sh" "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}/"
cp "${LOCALMEM_DIR}/config.py" "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}/"

SFT_ARGS=(
    --rollout-function-path slime.rollout.sft_rollout.generate_rollout
    --prompt-data "$SFT_DATASET"
    --input-key messages
    --rollout-shuffle
    --num-epoch 2
    --rollout-batch-size 16
    --global-batch-size 16

    --loss-type sft_loss
    --loss-mask-type qwen3_5
    --calculate-per-token-loss
    --disable-compute-advantages-and-returns
    --debug-train-only
)

# Tensor parallel size must divide the GPU count exactly. Default to 2 for
# multi-GPU runs, or 1 on a single GPU; override with LOCALMEM_TP_SIZE.
TP_SIZE="${LOCALMEM_TP_SIZE:-$(( TRAINING_GPUS >= 2 ? 2 : 1 ))}"

PERF_ARGS=(
    --tensor-model-parallel-size "$TP_SIZE"
    --sequence-parallel
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 1
    --expert-tensor-parallel-size 1

    --recompute-granularity full
    --recompute-method uniform
    --recompute-num-layers 1

    --use-dynamic-batch-size
    --max-tokens-per-gpu 16384
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-5
    --lr-decay-style cosine
    --min-lr 1e-6
    --lr-warmup-fraction 0.1
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.95

    --use-distributed-optimizer
    --optimizer-cpu-offload
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
)

MISC_ARGS=(
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-backend flash
)

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
export no_proxy="127.0.0.1,${MASTER_ADDR}"
ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "$TRAINING_GPUS" --disable-usage-stats --dashboard-host="${RAY_DASHBOARD_HOST:-127.0.0.1}" --dashboard-port="${RAY_DASHBOARD_PORT:-8265}"

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${PYTHONPATH}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"PYTORCH_CUDA_ALLOC_CONF\": \"expandable_segments:True\"
  }
}"

ray job submit --address="http://127.0.0.1:${RAY_DASHBOARD_PORT:-8265}" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 "${SLIME_DIR}/train_async.py" \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node "$TRAINING_GPUS" \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${SFT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   2>&1 | tee "${LOCALMEM_DIR}/logs/${EXP_NAME}.log"
