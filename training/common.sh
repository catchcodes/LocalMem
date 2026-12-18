#!/bin/bash
# Shared paths for the training launchers. Activate the training environment first.
LOCALMEM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." &>/dev/null && pwd)"
SLIME_DIR="${LOCALMEM_DIR}/slime"
MEGATRON_DIR="${MEGATRON_DIR:-${LOCALMEM_DIR}/Megatron-LM}"

if [[ ! -d "$MEGATRON_DIR/megatron" ]]; then
    echo "Set MEGATRON_DIR to a Megatron-LM checkout before launching training." >&2
    exit 1
fi

export PYTHONPATH="${LOCALMEM_DIR}:${SLIME_DIR}:${MEGATRON_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${LOCALMEM_DIR}/logs"

# Prefer the Hugging Face download, then check the original flat layout.
training_data_path() {
    local data_dir="${LOCALMEM_DIR}/datasets"
    local path="${data_dir}/LocalMem-Training-Data/$1"
    if [[ ! -f "$path" && -f "${data_dir}/$1" ]]; then
        path="${data_dir}/$1"
    fi
    printf '%s\n' "$path"
}

require_command() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "Required command not found: $1" >&2
        exit 1
    fi
}

require_path() {
    if [[ ! -e "$1" ]]; then
        echo "Required path does not exist: $1" >&2
        exit 1
    fi
}

require_gpu_count() {
    local requested="$1"
    local available
    available=$(tr ',' '\n' <<<"${CUDA_VISIBLE_DEVICES}" | wc -l)
    if (( requested > available )); then
        echo "Training requires ${requested} GPUs, but CUDA_VISIBLE_DEVICES exposes ${available}." >&2
        exit 1
    fi
}

# One-shot check (no retry/backoff): true if an HTTP endpoint already answers
# successfully, optionally requiring the response body to contain
# model_filter (e.g. a served-model-name). Used to decide whether a service
# still needs to be (re)launched.
http_service_up() {
    local host="$1" port="$2" path="$3" model_filter="${4:-}"
    local body
    body=$(curl -sf -m 5 "http://${host}:${port}${path}" 2>/dev/null) || return 1
    [[ -z "$model_filter" || "$body" == *"$model_filter"* ]]
}

# Poll an HTTP endpoint until it is ready or timeout elapses. Shared by the
# GRPO/OPD launchers so the judge, embedding, and OPD-teacher readiness
# checks use one consistent implementation instead of three duplicated loops.
wait_for_http_service() {
    local label="$1" host="$2" port="$3" path="$4" model_filter="${5:-}" timeout="${6:-3600}"
    local elapsed=0
    while ! http_service_up "$host" "$port" "$path" "$model_filter"; do
        if (( elapsed >= timeout )); then
            echo "[FATAL] ${label} on ${host}:${port} was not ready within ${timeout}s; aborting." >&2
            return 1
        fi
        sleep 5
        elapsed=$((elapsed + 5))
    done
    echo "  [OK] ${label} on ${host}:${port} is ready (${elapsed}s)."
}

# Opt-in (LOCALMEM_AUTOSTART_SERVICES=1): have the GRPO/OPD launchers start
# the judge LLM (training/qwen_35b.sh) and embedding servers
# (training/embedding.sh) themselves instead of requiring an operator to
# start them in a separate shell first.
#
# Autostart requires LOCALMEM_JUDGE_MODEL_PATH (and optionally
# LOCALMEM_EMBEDDING_MODEL_PATH); both scripts fail fast with a clear message
# when their model path is missing.
#
# This is deliberately idempotent and safe to call even when another
# training job on the same machine already has these services up: each
# service is probed first and is only launched if it is not already
# answering on its expected port, so this never double-launches vLLM onto an
# already-busy GPU/port. When the flag is unset (default), this is a no-op
# and callers fall through to wait_for_http_service against externally
# started services, matching the previous (pre-autostart) behavior exactly.
autostart_judge_and_embedding_if_requested() {
    if [[ "${LOCALMEM_AUTOSTART_SERVICES:-0}" != "1" ]]; then
        return 0
    fi

    local host="${LOCALMEM_LLM_HOST:-127.0.0.1}"
    local base_port="${LOCALMEM_LLM_BASE_PORT:-6000}"
    local n="${LOCALMEM_NUM_LLM_INSTANCES:-2}"
    local model="${LOCALMEM_STUDENT_MODEL:-Qwen3.5}"
    local judge_up=1
    for ((i = 0; i < n; i++)); do
        http_service_up "$host" "$((base_port + i))" "/v1/models" "$model" || judge_up=0
    done
    if (( judge_up )); then
        echo "[autostart] Judge LLM already serving '${model}' on ports ${base_port}..$((base_port + n - 1)); not relaunching."
    else
        local judge_script="${LOCALMEM_JUDGE_LAUNCH_SCRIPT:-${LOCALMEM_DIR}/training/qwen_35b.sh}"
        echo "[autostart] Judge LLM not fully up; launching ${judge_script}"
        bash "$judge_script"
    fi

    local embed_host="${LOCALMEM_EMBEDDING_HOST:-127.0.0.1}"
    local embed_base_port="${LOCALMEM_EMBEDDING_BASE_PORT:-5000}"
    local embed_up=1
    for p in "$embed_base_port" "$((embed_base_port + 1))"; do
        http_service_up "$embed_host" "$p" "/v1/models" || embed_up=0
    done
    if (( embed_up )); then
        echo "[autostart] Embedding service already up on ports ${embed_base_port}/$((embed_base_port + 1)); not relaunching."
    else
        local embed_script="${LOCALMEM_EMBEDDING_LAUNCH_SCRIPT:-${LOCALMEM_DIR}/training/embedding.sh}"
        echo "[autostart] Embedding service not fully up; launching ${embed_script}"
        bash "$embed_script"
    fi
}
