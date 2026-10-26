#!/bin/bash
set -eo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

require_command nvidia-smi
require_command ray
require_command python3
require_command curl

export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
export PYTHONUNBUFFERED=1
TRAINING_GPUS="${LOCALMEM_TRAINING_GPUS:-6}"
require_gpu_count "$TRAINING_GPUS"

source "${SLIME_DIR}/scripts/models/qwen3.5-4B.sh"

EXP_NAME="${LOCALMEM_GRPO_EXP_NAME:-Qwen3.5-4B-builder-sft-dsv4pro-clean-GRPO}"
HF_CHECKPOINT="${LOCALMEM_GRPO_HF_CHECKPOINT:-${LOCALMEM_DIR}/checkpoints/Qwen3.5-4B-builder-sft-dsv4pro-clean/hf_models/iter_0000517}"
REF_CHECKPOINT="${LOCALMEM_GRPO_REF_CHECKPOINT:-${LOCALMEM_DIR}/checkpoints/Qwen3.5-4B-builder-sft-dsv4pro-clean/torch_dist/iter_0000517}"
GRPO_DATASET="${LOCALMEM_GRPO_DATASET:-${LOCALMEM_DIR}/datasets/simplemem_rl_122b_qa_chunk10_filtered.jsonl}"
require_path "$HF_CHECKPOINT"
require_path "$REF_CHECKPOINT"
require_path "$GRPO_DATASET"

echo "Waiting for all vLLM services to become ready..."
TIMEOUT="${LOCALMEM_GRPO_WAIT_TIMEOUT:-3600}"
LLM_BASE_PORT="${LOCALMEM_LLM_BASE_PORT:-6000}"
NUM_LLM_INSTANCES="${LOCALMEM_NUM_LLM_INSTANCES:-2}"
EXPECTED_LLM_MODEL="${LOCALMEM_STUDENT_MODEL:-Qwen3.5}"

# Set LOCALMEM_AUTOSTART_SERVICES=1 to have this script launch the judge LLM
# (qwen_35b.sh) and embedding servers (embedding.sh) itself when they are not
# already up. Idempotent: a service already answering on its expected port
# is left alone, so this is safe even if another job on this machine is
# already using those services/GPUs. Default (unset) preserves the previous
# behavior of only waiting for externally started services.
autostart_judge_and_embedding_if_requested

LLM_HOST="${LOCALMEM_LLM_HOST:-127.0.0.1}"
for ((i = 0; i < NUM_LLM_INSTANCES; i++)); do
    wait_for_http_service "Judge LLM" "$LLM_HOST" "$((LLM_BASE_PORT + i))" "/v1/models" "$EXPECTED_LLM_MODEL" "$TIMEOUT"
done

EMBEDDING_HOST="${LOCALMEM_EMBEDDING_HOST:-127.0.0.1}"
EMBEDDING_BASE_PORT="${LOCALMEM_EMBEDDING_BASE_PORT:-5000}"
wait_for_http_service "Embedding service" "$EMBEDDING_HOST" "$EMBEDDING_BASE_PORT" "/v1/models" "" "$TIMEOUT"
wait_for_http_service "Embedding service" "$EMBEDDING_HOST" "$((EMBEDDING_BASE_PORT + 1))" "/v1/models" "" "$TIMEOUT"

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | { grep -o "NV[0-9][0-9]*" || true; } | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

CKPT_ARGS=(
    # To load tokenizer and other information, won't actually use model weight parameters from hf path
    --hf-checkpoint "$HF_CHECKPOINT"
    # Reference Model's Megatron format checkpoint
    --ref-load "$REF_CHECKPOINT"
    # Actor model loading path. Should typically match --save for checkpoint resumption
    # If empty or doesn't contain a valid checkpoint, loads from --ref-load instead
    --load "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}"
    # Model save path during training
    --save "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}"
    # Model save interval (steps)
    --save-interval 20  # Save every 20 steps to limit work lost between checkpoints.
)

mkdir -p "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}"
cp "${LOCALMEM_DIR}/training/localmem_grpo.sh" "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}/"
cp "${LOCALMEM_DIR}/config.py" "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}/"
cp "${LOCALMEM_DIR}/training/localmem_generate.py" "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}/"

ROLLOUT_ARGS=(
    --prompt-data "$GRPO_DATASET"
    --input-key prompt

    --rollout-shuffle
    --num-rollout 500
    --rollout-batch-size 6
    --n-samples-per-prompt 8
    --rollout-max-response-len 8192
    --rollout-temperature 1.0

    --global-batch-size 48
    --balance-data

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

GRPO_ARGS=(
    --advantage-estimator grpo
    --use-kl-loss
    --kl-loss-coef 0.01
    --kl-loss-type low_var_kl
    --entropy-coef 0.0
    --eps-clip 0.2
    --eps-clip-high 0.28
)

OPTIMIZER_ARGS=(
    --optimizer adam
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --optimizer-cpu-offload
    --overlap-cpu-optimizer-d2h-h2d
    --use-precision-aware-optimizer
)

SGLANG_ARGS=(
    --rollout-num-gpus-per-engine 2
    --sglang-mem-fraction-static 0.3
)

MISC_ARGS=(
    --colocate
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-backend flash
)

CUSTOM_ARGS=(
    --custom-generate-function-path training.localmem_generate.generate
    --custom-rm-path training.localmem_generate.reward_func
    --custom-reward-post-process-path training.localmem_generate.post_process_rewards
)

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
export no_proxy="127.0.0.1,${MASTER_ADDR}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8266}"
ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "$TRAINING_GPUS" --disable-usage-stats --dashboard-host="${RAY_DASHBOARD_HOST:-127.0.0.1}" --dashboard-port="$RAY_DASHBOARD_PORT"

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${PYTHONPATH}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"PYTORCH_CUDA_ALLOC_CONF\": \"max_split_size_mb:1024\",
    \"SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK\": \"False\"
  }
}"

ray job submit --address="http://127.0.0.1:${RAY_DASHBOARD_PORT}" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 "${SLIME_DIR}/train.py" \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node "$TRAINING_GPUS" \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${SGLANG_ARGS[@]}" \
   "${MISC_ARGS[@]}" \
   "${CUSTOM_ARGS[@]}" \
   2>&1 | tee "${LOCALMEM_DIR}/logs/${EXP_NAME}.log"
