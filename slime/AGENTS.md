# slime

slime is an LLM post-training framework for RL scaling, combining Megatron (training) with SGLang (rollout/inference).

## Entry Point

- `train.py` — main training entry point

## Key Directories

- `slime/` — core framework (backends/, ray/, rollout/, utils/)
- `slime_plugins/` — model-specific plugins (mbridge/, models/, rollout_buffer/)
- `tests/` — GPU integration tests + plugin contract tests
- `scripts/` — pre-configured run scripts per model
- `tools/` — checkpoint conversion tools

## Development Setup

```bash
# Install pre-commit hooks (required before committing)
apt install pre-commit -y
pre-commit install

# Run pre-commit checks
pre-commit run --all-files --show-diff-on-failure --color=always
```

## Code Style

- **Black** with line length 119
- **isort** with black profile
- **ruff** for linting (E, F, B, UP rules; ignores E402, E501)
- Line length 119 configured in `pyproject.toml`

## Running Tests

### Plugin Contract Tests (no GPU)
```bash
pip install -e . --no-deps
pytest tests/plugin_contracts/
```

### GPU Integration Tests
Tests are labeled in CI and run with GPU lock management:
```bash
python tests/ci/gpu_lock_exec.py --count <num_gpus> -- python <test_file>
```

### CI Labels
PR tests are gated by labels:
- `run-ci-short` — quick tests (4 GPUs)
- `run-ci-megatron` — full megatron tests (8 GPUs)
- `run-ci-sglang-config` — SGLang config tests (8 GPUs)
- `run-ci-ckpt` — checkpoint tests
- `run-ci-changed` — runs tests for changed files

## Arguments

Arguments come from three sources:
1. **Megatron arguments** — pass directly (e.g., `--tensor-model-parallel-size 2`)
2. **SGLang arguments** — prefix with `--sglang-` (e.g., `--sglang-mem-fraction-static 0.7`)
3. **slime-specific arguments** — see `slime/utils/arguments.py`

## Debugging

- `--debug-rollout-only` — only init SGLang, skip Megatron
- `--debug-train-only` — only init Megatron, skip SGLang
- `--save-debug-rollout-data <path>` — save rollout data for replay
- `--load-debug-rollout-data <path>` — load saved rollout data
- `--check-weight-update-equal` — verify weight sync between Megatron and SGLang

See `docs/en/developer_guide/debug.md` for precision alignment and IMA debugging tips.

## Model Conversion

Use `tools/convert_hf_to_torch_dist.py` to convert HuggingFace checkpoints to Megatron format:
```bash
PYTHONPATH=/root/src/Megatron-LM torchrun --nproc-per-node 8 tools/convert_hf_to_torch_dist.py \
    ${MODEL_ARGS[@]} \
    --hf-checkpoint /path/to/hf/ \
    --save /path/to/torch_dist/
```

## Common Issues

- **INT4/quantized models**: Ensure `config.json` `quantization_config.ignore` includes non-Linear weights (e.g., `mlp.gate.weight`, `model.embed_tokens.weight`)
- **KL divergence != 0 on first step**: Try `--attention-backend flash` to avoid non-deterministic Transformer Engine kernels
- **MoE training issues**: Enable `--moe-permute-fusion`

## Examples

### LocalMem Memory Builder

Located at `examples/localmem/`, trains MemoryBuilder using QA-based rewards.

**Training data formats:**
- SFT: `datasets/memory_builder.jsonl` with `messages` and `response` fields
- GRPO: `datasets/Memalpha/train.parquet` with `chunks` and `questions_and_answers`

**Key files:**
- `localmem_rollout.py` — rollout function with QA-based reward
- `lancedb_sim.py` — in-memory LanceDB mock for training
- `reward.py` — QA accuracy reward (EM + F1 + BLEU)

**Usage:**
```bash
# SFT
cd examples/localmem && bash run_sft.sh

# GRPO
cd examples/localmem && bash run_grpo.sh
```

**Test:**
```bash
python examples/localmem/test_localmem.py
```