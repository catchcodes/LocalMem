#!/bin/bash
# HF <-> Megatron torch_dist checkpoint conversion helpers.
#
# This is a worked-example scratch script, not a parameterized CLI: set the
# environment variables below to the checkpoints you are converting. Every
# conversion step is independent; comment out the steps you do not need.
#
# Required for HF -> torch_dist:
#   CONVERT_HF_CHECKPOINT   HF checkpoint directory
#   CONVERT_TORCH_DIST_OUT  Destination directory for torch_dist output
#
# Required for torch_dist -> HF (only when RUN_TORCH_DIST_TO_HF=1):
#   CONVERT_TD_INPUT_DIR    Directory containing iter_* subdirectories
#   CONVERT_TD_ORIGIN_HF    Original HF checkpoint used to rebuild weights
#
# Optional:
#   CONVERT_ITER            Iteration name for the reverse conversion (default 0000149)
#   CONVERT_DEVICE          CUDA device for the conversion (default 0)
set -eo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

require_command python3

if [[ -n "${CONVERT_ACTIVATE_ENV:-}" ]]; then
    # shellcheck disable=SC1091
    source "$(conda info --base 2>/dev/null || echo /opt/conda)/etc/profile.d/conda.sh"
    conda activate "$CONVERT_ACTIVATE_ENV"
fi

source "${SLIME_DIR}/scripts/models/qwen3.5-4B.sh"

export MASTER_PORT="${MASTER_PORT:-12345}"
export CUDA_VISIBLE_DEVICES="${CONVERT_DEVICE:-0}"
export WORLD_SIZE=1

# ---------------------------------------------------------------------------
# HF -> torch_dist
# ---------------------------------------------------------------------------
if [[ -z "${CONVERT_HF_CHECKPOINT:-}" || -z "${CONVERT_TORCH_DIST_OUT:-}" ]]; then
    echo "Set CONVERT_HF_CHECKPOINT and CONVERT_TORCH_DIST_OUT before running." >&2
    exit 1
fi
require_path "$CONVERT_HF_CHECKPOINT"

python -u "${SLIME_DIR}/tools/convert_hf_to_torch_dist.py" \
    "${MODEL_ARGS[@]}" \
    --hf-checkpoint "$CONVERT_HF_CHECKPOINT" \
    --save "$CONVERT_TORCH_DIST_OUT"

# ---------------------------------------------------------------------------
# torch_dist -> HF (opt-in)
# ---------------------------------------------------------------------------
if [[ "${RUN_TORCH_DIST_TO_HF:-0}" == "1" ]]; then
    if [[ -z "${CONVERT_TD_INPUT_DIR:-}" || -z "${CONVERT_TD_ORIGIN_HF:-}" ]]; then
        echo "Set CONVERT_TD_INPUT_DIR and CONVERT_TD_ORIGIN_HF for the reverse conversion." >&2
        exit 1
    fi
    require_path "$CONVERT_TD_INPUT_DIR"
    require_path "$CONVERT_TD_ORIGIN_HF"

    iter="${CONVERT_ITER:-0000149}"
    python -u "${SLIME_DIR}/tools/convert_torch_dist_to_hf.py" \
        --input-dir "${CONVERT_TD_INPUT_DIR}/iter_${iter}" \
        --output-dir "${CONVERT_TD_INPUT_DIR}/hf_models/iter_${iter}" \
        --origin-hf-dir "$CONVERT_TD_ORIGIN_HF"
fi
