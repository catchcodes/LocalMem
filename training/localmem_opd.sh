#!/bin/bash
set -eo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

require_command curl
require_command nvidia-smi
require_command ray
require_command python3
#
# Multi-Teacher On-Policy Distillation (OPD) training for a unified 4B student
# that does BOTH MemoryBuilder extraction AND TierRetriever(v8) Plan/Gap-Plan
# retrieval-query-planning.
#
# One rollout (training.localmem_opd_generate.generate) =
#   1. MemoryBuilder chunk extraction (on-policy, student)         -> chunk_role=builder
#   2. Per-question 4-Tier + FALLBACK ladder (core/tier_retriever.py):
#        Tier1/2: semantic search (no LLM)      -> Judge (external, fixed LLM)
#        Tier3:   Plan (on-policy, student)      -> chunk_role=plan
#        Tier4:   Gap-Plan (on-policy, student)   -> chunk_role=gap_plan
#      Answer generation stays on the external, fixed judge LLM.
#   Reward = mean F1(pred_answer, gold_answer) over qa_list, broadcast to
#   every trainable chunk of that sample.
#
# Multi-Teacher OPD: each trainable chunk's teacher log-probs are queried
# from a DIFFERENT teacher sglang server depending on chunk_role:
#   - chunk_role=builder          -> MemoryBuilder-GRPO teacher (iter_0000039)
#   - chunk_role=plan / gap_plan  -> MemoryRetriever-SFT(tier) teacher (iter_0000435)
# and the OPD reverse-KL penalty (--use-opd --opd-type sglang) is applied on
# top of the real GRPO F1 reward.
#
# GPU budget: 8x A100 80GB
#   GPU 0-3: student actor + rollout (colocate, TP=2 x DP=2)
#   GPU 4:   embedding (port 5000, vLLM, frac=0.1) + Builder-Teacher   (sglang, port 13141)
#   GPU 5:   embedding (port 5001, vLLM, frac=0.1) + Retriever-Teacher (sglang, port 13142)
#   GPU 6:   judge LLM instance 1 (Qwen3.5-35B-A3B, vLLM, port 6000)
#   GPU 7:   judge LLM instance 2 (Qwen3.5-35B-A3B, vLLM, port 6001)

# By default this script only waits for the external judge and embedding
# services (start them in a separate shell before running this script). Set
# LOCALMEM_AUTOSTART_SERVICES=1 to have it launch qwen_35b.sh/embedding.sh
# itself when they are not already up (idempotent: already-running services
# on their expected ports are left alone, so this is safe to enable even
# when another job on this machine is already using them).
autostart_judge_and_embedding_if_requested

# 2. Launch the two OPD teacher sglang servers
#    - Builder-Teacher: MemoryBuilder GRPO checkpoint (chunk_role=builder)
#    - Retriever-Teacher: MemoryRetriever SFT(tier) checkpoint (chunk_role=plan/gap_plan)

BUILDER_TEACHER_MODEL="${OPD_BUILDER_TEACHER_MODEL:-${LOCALMEM_DIR}/checkpoints/Qwen3.5-4B-builder-sft-dsv4pro-clean-349-GRPO/hf_models/iter_0000039}"
RETRIEVER_TEACHER_MODEL="${OPD_RETRIEVER_TEACHER_MODEL:-${LOCALMEM_DIR}/checkpoints/Qwen3.5-4B-retrieval-sft-tier/hf_models/iter_0000435}"
BUILDER_WARMSTART_DIR="${OPD_BUILDER_WARMSTART_DIR:-${LOCALMEM_DIR}/checkpoints/Qwen3.5-4B-builder-sft-dsv4pro-clean-349-GRPO}"
OPD_DATASET="${OPD_DATASET:-${LOCALMEM_DIR}/datasets/simplemem_rl_122b_qa_chunk10_filtered.jsonl}"

require_path "$BUILDER_TEACHER_MODEL"
require_path "$RETRIEVER_TEACHER_MODEL"
require_path "${BUILDER_WARMSTART_DIR}/hf_models/iter_0000039"
require_path "${BUILDER_WARMSTART_DIR}/torch_dist/iter_0000039"
require_path "$OPD_DATASET"

BUILDER_TEACHER_PORT=13141
RETRIEVER_TEACHER_PORT=13142
TEACHER_BIND_HOST="${OPD_TEACHER_BIND_HOST:-127.0.0.1}"
TEACHER_CONNECT_HOST="${OPD_TEACHER_CONNECT_HOST:-127.0.0.1}"

# Teacher servers need two GPUs of their own, separate from the student
# training set (which defaults to 0,1,2,3). Default: the two device ids
# immediately after the highest training id. Override with OPD_TEACHER_GPUS
# (comma or space separated) on a different layout.
if [[ -n "${OPD_TEACHER_GPUS:-}" ]]; then
    read -r -a TEACHER_GPUS <<<"${OPD_TEACHER_GPUS//,/ }"
else
    IFS=',' read -r -a TRAIN_GPUS <<<"${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    MAX_TRAIN_GPU="${TRAIN_GPUS[0]:-0}"
    for gpu in "${TRAIN_GPUS[@]}"; do
        [[ "$gpu" =~ ^[0-9]+$ ]] || continue
        (( gpu > MAX_TRAIN_GPU )) && MAX_TRAIN_GPU="$gpu"
    done
    TEACHER_GPUS=($(( MAX_TRAIN_GPU + 1 )) $(( MAX_TRAIN_GPU + 2 )))
fi
BUILDER_TEACHER_GPU="${TEACHER_GPUS[0]:-0}"
RETRIEVER_TEACHER_GPU="${TEACHER_GPUS[1]:-${TEACHER_GPUS[0]:-0}}"

LOG_DIR="${LOCALMEM_LOG_DIR:-${LOCALMEM_DIR}/logs}/opd_teachers"
mkdir -p "$LOG_DIR"

CUDA_VISIBLE_DEVICES="$BUILDER_TEACHER_GPU" python3 -m sglang.launch_server \
    --model-path "$BUILDER_TEACHER_MODEL" \
    --host "$TEACHER_BIND_HOST" \
    --port "$BUILDER_TEACHER_PORT" \
    --tp 1 \
    --chunked-prefill-size 4096 \
    --mem-fraction-static 0.75 \
    > "${LOG_DIR}/builder_teacher.log" 2>&1 &
BUILDER_TEACHER_PID=$!

CUDA_VISIBLE_DEVICES="$RETRIEVER_TEACHER_GPU" python3 -m sglang.launch_server \
    --model-path "$RETRIEVER_TEACHER_MODEL" \
    --host "$TEACHER_BIND_HOST" \
    --port "$RETRIEVER_TEACHER_PORT" \
    --tp 1 \
    --chunked-prefill-size 4096 \
    --mem-fraction-static 0.75 \
    > "${LOG_DIR}/retriever_teacher.log" 2>&1 &
RETRIEVER_TEACHER_PID=$!

cleanup_teachers() {
    kill "$BUILDER_TEACHER_PID" "$RETRIEVER_TEACHER_PID" 2>/dev/null || true
}
trap cleanup_teachers EXIT INT TERM

echo "Waiting for judge, embedding, and OPD teacher services to become ready..."
TIMEOUT="${LOCALMEM_OPD_WAIT_TIMEOUT:-3600}"

# judge LLM (vLLM, OpenAI-compatible /v1/models)
LLM_BASE_PORT="${LOCALMEM_LLM_BASE_PORT:-6000}"
NUM_LLM_INSTANCES="${LOCALMEM_NUM_LLM_INSTANCES:-2}"
EXPECTED_LLM_MODEL="${LOCALMEM_STUDENT_MODEL:-Qwen3.5}"
LLM_HOST="${LOCALMEM_LLM_HOST:-127.0.0.1}"
for ((i = 0; i < NUM_LLM_INSTANCES; i++)); do
    wait_for_http_service "Judge LLM" "$LLM_HOST" "$((LLM_BASE_PORT + i))" "/v1/models" "$EXPECTED_LLM_MODEL" "$TIMEOUT"
done

# embedding service (vLLM pooling runner, OpenAI-compatible /v1/models)
EMBEDDING_HOST="${LOCALMEM_EMBEDDING_HOST:-127.0.0.1}"
EMBEDDING_BASE_PORT="${LOCALMEM_EMBEDDING_BASE_PORT:-5000}"
wait_for_http_service "Embedding service" "$EMBEDDING_HOST" "$EMBEDDING_BASE_PORT" "/v1/models" "" "$TIMEOUT"
wait_for_http_service "Embedding service" "$EMBEDDING_HOST" "$((EMBEDDING_BASE_PORT + 1))" "/v1/models" "" "$TIMEOUT"

# OPD teacher servers (sglang, /health_generate)
wait_for_http_service "OPD Builder-Teacher" "$TEACHER_CONNECT_HOST" "$BUILDER_TEACHER_PORT" "/health_generate" "" "$TIMEOUT"
wait_for_http_service "OPD Retriever-Teacher" "$TEACHER_CONNECT_HOST" "$RETRIEVER_TEACHER_PORT" "/health_generate" "" "$TIMEOUT"

# 3. Student training (slime + Megatron, 4 GPUs)

export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PYTHONUNBUFFERED=1

# Multi-Teacher OPD routing: chunk_role -> teacher sglang server URL
# (consumed by training/localmem_opd_generate.py:_teacher_url_for_role)
export OPD_BUILDER_TEACHER_URL="http://${TEACHER_CONNECT_HOST}:${BUILDER_TEACHER_PORT}/generate"
export OPD_RETRIEVER_TEACHER_URL="http://${TEACHER_CONNECT_HOST}:${RETRIEVER_TEACHER_PORT}/generate"

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | { grep -o "NV[0-9][0-9]*" || true; } | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

source "${SLIME_DIR}/scripts/models/qwen3.5-4B.sh"

EXP_NAME="Qwen3.5-4B-localmem-opd-multiteacher"
# Warm-start the student from the Builder-GRPO checkpoint (the SAME weights
# as BUILDER_TEACHER_MODEL / iter_0000039 above), instead of cold-starting
# from the raw BASE Qwen3.5-4B. Rationale: with a from-scratch base-model
# init, the "builder" role (long, high-effort, multi-field JSON extraction)
# had an ~82% format-failure rate in practice (base model defaults to
# emitting an empty "[]" to trivially satisfy the JSON-array requirement),
# while "plan"/"gap_plan" (short, few-field JSON) only had ~15-20% failure
# even from the cold base model. Initializing from a checkpoint that
# already does the builder task well collapses that failure rate from
# step 0, and also means the OPD reverse-KL penalty for builder chunks
# starts near 0 (student == teacher initially) instead of fighting a
# completely untrained policy. Plan/gap_plan chunks are unaffected in
# principle (this checkpoint is still a generally-capable Qwen3.5-4B
# instruct model) and continue to be shaped by the Retriever-Teacher OPD
# KL + GRPO reward as before.
#
# torch_dist checkpoint converted via:
#   slime/tools/convert_hf_to_torch_dist.py --hf-checkpoint <hf_models/iter_0000039> \
#       --save checkpoints/Qwen3.5-4B-builder-sft-dsv4pro-clean-GRPO/torch_dist/iter_0000039
CKPT_ARGS=(
    --hf-checkpoint "${BUILDER_WARMSTART_DIR}/hf_models/iter_0000039"
    --ref-load "${BUILDER_WARMSTART_DIR}/torch_dist/iter_0000039"
    --load "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}"
    --save "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}"
    --save-interval 20
)

mkdir -p "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}"
cp "${LOCALMEM_DIR}/training/localmem_opd.sh" "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}/"
cp "${LOCALMEM_DIR}/config.py" "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}/"
cp "${LOCALMEM_DIR}/training/localmem_opd_generate.py" "${LOCALMEM_DIR}/checkpoints/${EXP_NAME}/"

ROLLOUT_ARGS=(
    # Single dataset: prompt = dialogue windows for the WHOLE conversation,
    # metadata.qa_list = the QA slice for that same conversation. No dataset
    # mixing needed -- MemoryBuilder + TierRetriever run inside ONE rollout.
    --prompt-data "$OPD_DATASET"
    --input-key prompt
    --rollout-shuffle
    --num-rollout 500
    --rollout-batch-size 2
    --n-samples-per-prompt 8
    --rollout-max-response-len 8192
    --rollout-temperature 1.0

    --global-batch-size 16
    --balance-data
)

# Tensor parallel size must divide the training GPU count exactly. Default to
# 2 for multi-GPU runs, or 1 on a single GPU; override with LOCALMEM_TP_SIZE.
OPD_TRAINING_GPUS="${LOCALMEM_TRAINING_GPUS:-4}"
TP_SIZE="${LOCALMEM_TP_SIZE:-$(( OPD_TRAINING_GPUS >= 2 ? 2 : 1 ))}"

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

    # Multi-Teacher OPD: reverse-KL penalty on top of the GRPO advantage.
    # Teacher log-probs are populated per-chunk by
    # training.localmem_opd_generate.reward_func (custom-rm-path below),
    # routed to the Builder-Teacher / Retriever-Teacher sglang servers by
    # chunk_role. --opd-teacher-load must NOT be set for opd-type=sglang.
    --use-opd
    --opd-type sglang
    --opd-kl-coef 0.01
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
    --custom-generate-function-path training.localmem_opd_generate.generate
    --custom-rm-path training.localmem_opd_generate.reward_func
    --custom-reward-post-process-path training.localmem_opd_generate.post_process_rewards
)

export MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
export no_proxy="127.0.0.1,${MASTER_ADDR}"
ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${LOCALMEM_TRAINING_GPUS:-4}" --disable-usage-stats --dashboard-host="${RAY_DASHBOARD_HOST:-127.0.0.1}" --dashboard-port=8266

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${PYTHONPATH}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"PYTORCH_CUDA_ALLOC_CONF\": \"max_split_size_mb:1024\",
    \"SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK\": \"False\",
    \"OPD_BUILDER_TEACHER_URL\": \"${OPD_BUILDER_TEACHER_URL}\",
    \"OPD_RETRIEVER_TEACHER_URL\": \"${OPD_RETRIEVER_TEACHER_URL}\"
  }
}"

ray job submit --address="http://127.0.0.1:8266" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 "${SLIME_DIR}/train.py" \
   --actor-num-nodes 1 \
   --actor-num-gpus-per-node 4 \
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
