# Training LocalMem

Run all commands from the [repository root](../README.md) in a dedicated training environment.

Both memory models use the Qwen3.5-4B architecture and are trained on 8x
NVIDIA A100-SXM4-80GB with the [slime](https://github.com/THUDM/slime) framework
(Megatron + SGLang) in bf16. The Archiver is SFT-initialized and then optimized
with GRPO; the Enquirer is trained with SFT.

## Training environment (Slime)

Training requires a dedicated Slime environment (CUDA 12.9, PyTorch,
SGLang, flash-attn, Megatron-LM). Bootstrap it with the vendored script:

```bash
bash slime/build_conda.sh                    # creates and populates the `slime` env
conda activate slime                         # use `micromamba activate slime` if conda is not on PATH
python -m pip install -r requirements-train.txt
export MEGATRON_DIR=/path/to/Megatron-LM     # e.g. the checkout cloned by build_conda.sh
```

`slime/build_conda.sh` creates the `slime` conda environment, installs the
CUDA/Torch/SGLang stack, clones Megatron-LM at a pinned commit, installs Slime
and applies the SGLang/Megatron patches. It installs Megatron-LM and Slime next
to `$BASE_DIR` (default `/root`); set `MEGATRON_DIR` to the checkout the
launchers should use. `requirements-train.txt` then adds the LocalMem rollout
adapters' extra dependencies (LanceDB, the benchmark scoring libraries, etc.)
on top of that stack.

## Training data

[Download the prepared files](../README.md#datasets) to `datasets/LocalMem-Training-Data/`.
All four launchers use this directory. If a file is missing, they also check
`datasets/` for that filename. An explicit file path always takes priority.

| Launcher | File path override |
| --- | --- |
| Archiver SFT | `LOCALMEM_SFT_DATASET` |
| Enquirer SFT | `LOCALMEM_RETRIEVAL_SFT_DATASET` |
| GRPO | `LOCALMEM_GRPO_DATASET` |
| OPD | `OPD_DATASET` |

### Optional data preparation

Skip this step when using the released data. The following commands write
to the same filenames as the download. Choose another `--output-path` to
keep both versions.

```bash
# memory-builder JSONL -> SFT parquet
python training/sft_data_preprocess.py \
  --input-path ./datasets/memory_builder_dsv4pro_all.jsonl \
  --output-path ./datasets/LocalMem-Training-Data/simplemem_memory_builder_sft_dsv4pro_all_clean.parquet

# builder output + Memalpha -> RL JSONL
python training/rl_data_preprocess.py \
  --builder-path ./outputs/memory_builder.jsonl \
  --dataset-path ./datasets/Memalpha \
  --allow-positional-alignment \
  --output-path ./datasets/LocalMem-Training-Data/simplemem_rl_122b_qa_chunk10_filtered.jsonl
```

Prefer adding a shared `instance_id` or `sample_idx` to both files. The
positional flag is only for legacy files after verifying that both inputs use
the same sample order; without it, unmatched rows fail instead of producing
empty prompts.

`scripts/generate_tier_sft_data.py` builds Plan/GapPlan SFT data from an
existing LanceDB index and a Memalpha parquet file; see
`python scripts/generate_tier_sft_data.py --help`.

## Launch training

The launchers require compatible checkpoints, Slime, Megatron-LM, Ray,
SGLang/vLLM services and the data files named in each script; they target the
original multi-GPU layout. Set `MEGATRON_DIR` to a compatible Megatron-LM
checkout — the launcher checks it before starting:

```bash
export MEGATRON_DIR=/path/to/Megatron-LM
export PYTHONPATH="$PWD:$PWD/slime:$MEGATRON_DIR${PYTHONPATH:+:$PYTHONPATH}"
```

```bash
bash training/localmem_sft.sh        # Archiver SFT
bash training/retrieval_sft.sh       # Enquirer SFT
bash training/localmem_grpo.sh       # Archiver GRPO
bash training/localmem_opd.sh        # preliminary Uni-GRPO / OPD study
```

Each launcher binds Ray to loopback and uses the GPU count in
`LOCALMEM_TRAINING_GPUS`, which must not exceed the devices in
`CUDA_VISIBLE_DEVICES`. Tensor-parallel size adapts to the GPU count
(`LOCALMEM_TP_SIZE` to override). Unlike the original experiment scripts, the
launchers never terminate pre-existing Ray, Python, SGLang or vLLM processes.

Start the judge/answer and embedding services before GRPO or OPD, or set
`LOCALMEM_AUTOSTART_SERVICES=1` to have the launchers start
`training/qwen_35b.sh` and `training/embedding.sh` themselves (idempotent: each
service is probed first and only relaunched when it is not already answering).
OPD additionally needs two teacher SGLang endpoints
(`OPD_BUILDER_TEACHER_URL`, `OPD_RETRIEVER_TEACHER_URL`) and always starts its
own teacher servers, since those are experiment-specific checkpoints.

See the paper appendix for the full hyperparameter table and OPD details.
`training/convert.sh` converts between HF and Megatron torch_dist checkpoints
(set `CONVERT_HF_CHECKPOINT` and `CONVERT_TORCH_DIST_OUT`).

## Reproducing the reported numbers

The paper's main results use the Qwen3.5-4B SFT+GRPO Archiver and the Qwen3.5-4B
SFT Enquirer with a frozen Qwen3.5-122B-A10B-FP8 judge/answer model. The
paper uses progressive retrieval (`--route-mode tier`, `MAX_TIER=4`).
LoCoMo results are averaged over three independent runs.
