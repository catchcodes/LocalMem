<div align="center">
<h1>LocalMem</h1>
<h3>Learning to Archive and Retrieve Long-Term Memory for LLM Agents</h3>

**Accepted at ICLR 2027**

[Bin Ouyang](https://github.com/catchcodes)<sup>1,\*</sup>, [Lianghui Zhu](https://github.com/Unrealluver)<sup>1,\*</sup>, Ruting Jia<sup>1</sup>, Shikang Wang<sup>1</sup>, [Haocheng Shen](https://scholar.google.com/citations?user=AfC_R58AAAAJ&hl=en)<sup>2</sup>, [Longjin Ran](https://github.com/shanren7)<sup>2</sup>, [Wenyu Liu](http://eic.hust.edu.cn/professor/liuwenyu/)<sup>1</sup>, [Xinggang Wang](https://xwcv.github.io/)<sup>1,&nbsp;📧</sup>

<sup>1</sup> Huazhong University of Science and Technology, <sup>2</sup> vivo Mobile Communication Co., Ltd

(\* equal contribution, 📧 corresponding author)

[Overview](#overview) &nbsp;|&nbsp; [Results](#results) &nbsp;|&nbsp; [Install](#install) &nbsp;|&nbsp; [Quick Start](#quick-start) &nbsp;|&nbsp; [Evaluation](#evaluation) &nbsp;|&nbsp; [Training](#training) &nbsp;|&nbsp; [Citation](#citation)

</div>

LocalMem is a plug-and-play memory-management system for long-term interactive
agents. It learns **what to preserve** with a 4B Memory Archiver and **how much
evidence to retrieve** with a 4B Memory Enquirer, decoupling memory management from the Answer Model. To keep interaction
histories local, run the memory services locally. Remote endpoints receive
the content included in their prompts.

---

## Abstract

Long-term interactive agents need external memory to retain information across
interactions and recover information required by later queries. Existing systems
commonly use fixed memory-management rules and general-purpose large language
models (LLMs), e.g., GPT-4o, for memory operations. However, fixed rules often
store or retrieve misaligned memory evidence, while reliance on cloud-hosted LLMs
raises operating costs and privacy risks.

We present LocalMem, a plug-and-play memory-management system with separate local
language models for memory construction and retrieval. For memory construction, a
4B reinforced **Memory Archiver** is optimized with the proposed unified memory
reward to learn what information to preserve. For memory retrieval, a 4B
SFT-trained **Memory Enquirer** uses progressive retrieval to acquire additional
evidence only when needed, improving the accuracy-efficiency trade-off. LocalMem
achieves state-of-the-art performance: **69.3 $Overall_5$ F1 on LoCoMo10** and
**81.8% LLM-as-a-Judge accuracy on LongMemEval-S**. Controlled ablations show
that the trained 4B Archiver outperforms a prompted 122B Archiver by 4.1 F1,
while progressive retrieval improves F1 by 1.5 over fixed top-$k$ retrieval.

---

## Overview

<p align="center">
  <img src="assets/localmem_overview.png" alt="Overview of LocalMem: Store, Retrieve, Answer" width="100%">
</p>

<p align="center"><em>Overview of LocalMem. <b>Store:</b> the Memory Archiver converts long
context input into structured memory items stored in a persistent memory bank.
<b>Retrieve:</b> the Memory Enquirer progressively retrieves memory items
through semantic, lexical, and structured views. <b>Answer:</b> a frozen Answer
Model generates the final response.</em></p>

LocalMem consists of three stages — **Store**, **Retrieve**, and **Answer** —
with the two memory models trained locally and the judge/answer model frozen.

**Multi-view indexing.** Each memory item $m_k$ is indexed three ways,
$I(m_k) = \{s_k, l_k, u_k\}$: a dense semantic embedding $s_k$, a BM25-style
lexical index $l_k$ over extracted keywords, and structured metadata $u_k$ used
for symbolic filtering.

**Progressive retrieval.** Tiers 1–2 use fixed dense candidate sizes
($k=15$, then $k=25$). If the frozen judge still finds the evidence
insufficient, the Memory Enquirer produces a structured plan (Tier 3) and a
gap-refinement pass (Tier 4) that target the information still missing rather
than repeatedly expanding the same semantic neighbourhood. Retrieval stops at
the first tier the judge accepts, or at the final tier.

**Memory training.** The Memory Archiver is SFT-initialized then optimized with
GRPO under a unified memory reward: every parseable window-level generation
receives the conversation-level QA F1, malformed outputs receive a $-1$ format
penalty, and advantages are group-normalized across sibling rollouts at the same
window position. The Memory Enquirer is trained separately with SFT to emit the
Tier 3 plans and Tier 4 gap refinements.

---

## Results

### LoCoMo10

Baselines are grouped by Answer Model and taken from the respective papers.
$Overall_4$ / $Overall_5$ denote question-count-weighted F1 over the four
non-adversarial categories and all five categories (official counts
282/321/96/841/446 for MH/Temp/OD/SH/Adv).

<p align="center">
  <img src="assets/locomo10.png" alt="LoCoMo10 Results" width="100%">
</p>

Using the open-source Qwen3.5-122B as the Answer Model, LocalMem reaches
**69.3 $Overall_5$ F1**, outperforming all reported systems. Paired with GPT-4o
without retraining, the same learned memory reaches 64.8 $Overall_5$ F1, above
every reported GPT-4o-based method (see the paper for the full table).

### LongMemEval-S

LLM-as-a-Judge accuracy, following the official LongMemEval evaluation protocol:

| Method | Memory Model | Answer Model | Acc |
| --- | --- | --- | --- |
| Mem-$\alpha{}$ | Qwen3-4B | Qwen3-32B | 52.0 |
| Mem-T | Qwen3-4B | -- | 65.8 |
| LightMem | GLM-4.6 | GLM-4.6 | 73.2 |
| MemVerse | Qwen2.5-7B | GPT-5.1 | 77.0 |
| **LocalMem (Ours)** | **Qwen3.5-4B** | **Qwen3.5-122B** | **81.8** |

---

## Architecture

| Component | Code | Paper |
| --- | --- | --- |
| Memory Archiver | `core/memory_builder.py` | Store stage, window → structured entries |
| Persistent memory bank | `database/vector_store.py` | LanceDB table, three-view index |
| Progressive retrieval | `core/tier_retriever.py` | Tiers 1–4 + fallback, sufficiency judge |
| Flat multi-view retrieval | `core/hybrid_retriever.py` | Planning + reflection variant (`ROUTE_MODE=standard`) |
| Answer Model | `core/answer_generator.py` | Frozen Answer Model |
| Prompt templates | `core/prompts.py` | Appendix prompt templates |
| Rollout / reward | `training/localmem_generate.py`, `training/localmem_opd_generate.py` | Unified memory reward, Uni-GRPO/OPD |

The `ROUTE_MODE` config value defaults to `standard` (the flat multi-view
retriever). Set `ROUTE_MODE=tier` or pass `--route-mode tier` to the benchmark
scripts to run the progressive Tier 1–4 pipeline used for the paper's results.

---

## Repository Layout

```text
core/                 Memory building, retrieval, prompts, answer generation
database/             LanceDB-backed vector and metadata store
models/               Pydantic data models
utils/                LLM and embedding clients
scripts/              LoCoMo/LongMemEval evaluation and data-generation tools
training/             Slime rollout functions and data preprocessing
tests/                Offline unit tests (no GPU, no network)
tools/                Launcher dry-run validation helper
slime/                Vendored Slime training framework
main.py               Synchronous LocalMemSystem API
config.py             Environment-backed runtime configuration
```

---

## Install

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Dependencies are split so the core pipeline stays lightweight:

| File | Purpose |
| --- | --- |
| `requirements.txt` | Core pipeline (CPU inference + tests) |
| `requirements-eval.txt` | Benchmark evaluation (PyTorch, NLTK, ROUGE, BERTScore) |
| `requirements-train.txt` | Slime training / rollout adapters (CUDA, vLLM, SGLang) |

Install the evaluation extras only for the benchmark scripts, and the training
extras only for the Slime launchers. Both pull platform-specific CUDA wheels;
install the CUDA-matched PyTorch build first when the default wheel does not fit
your machine.

### Training environment (Slime)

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

### Requirements

- Python 3.10 or newer
- An OpenAI-compatible chat-completion service (memory extraction, planning,
  judging, answering)
- A local SentenceTransformers embedding model (the default `qwen3-0.6b`
  resolves to `pretrained/Qwen3-Embedding-0.6B`, which you must place yourself)
- CUDA/PyTorch and 8 GPUs for training; Megatron-LM and a compatible
  Slime/SGLang environment

### Models and data

The repository does not ship checkpoints or benchmarks. Place them under the
git-ignored directories, for example:

```bash
mkdir -p pretrained
# Qwen3-Embedding-0.6B -> ./pretrained/Qwen3-Embedding-0.6B
# Qwen3.5-4B           -> ./pretrained/Qwen3.5-4B
# memory-builder / enquirer checkpoints -> ./checkpoints/<name>/hf_models/iter_*
```

Benchmarks used in the paper: [LoCoMo10](https://github.com/snap-research/locomo)
(`datasets/locomo/data/locomo10.json`) and
[LongMemEval](https://github.com/xiaowu0162/LongMemEval)
(`datasets/longmemeval-cleaned/`). Note that LoCoMo is CC BY-NC 4.0
(non-commercial).

The examples below test the pipeline with your own services. Reproducing the
paper scores requires the trained Archiver and Enquirer checkpoints.

---

## Configuration

Configuration is read from `config.py`, with environment variables taking
precedence. Start from `.env.example` (copy it to `.env`, which is git-ignored)
or export variables directly. The template selects `tier` for the paper
workflow. Without an override, the Python API uses `standard`.

| Variable | Purpose | Default |
| --- | --- | --- |
| `OPENAI_API_KEY` | Chat API credential | empty |
| `OPENAI_BASE_URL` | Answer LLM endpoint | `http://localhost:8000/v1` |
| `LLM_MODEL` | Model name sent to chat endpoints | `Qwen3.5` |
| `MEMORY_BUILDER_BASE_URL` | Memory extraction endpoint | `http://localhost:8000/v1` |
| `RETRIEVAL_BASE_URL` | Retrieval planner endpoint | `http://localhost:8000/v1` |
| `RETRIEVAL_URLS` | Optional comma-separated retriever pool | unset |
| `RETRIEVAL_JUDGE_BASE_URL` | Tier judge endpoint | `http://localhost:8000/v1` |
| `JUDGE_BASE_URL` / `JUDGE_MODEL` | Tier judge client | `localhost:8000/v1` / `Qwen3.5` |
| `EMBEDDING_MODEL` | Local embedding name or path | `qwen3-0.6b` |
| `EMBEDDING_DIMENSION` | Expected vector dimension | `1024` |
| `EMBEDDING_API_KEY` | Optional remote embedding credential | empty |
| `ALLOW_EMBEDDING_FALLBACK` | Allow explicit dimension-checked fallback | `false` |
| `LANCEDB_PATH` | LanceDB directory | `./lancedb` |
| `SAVE_DIR` | Extraction/evaluation output directory | `./outputs` |
| `ROUTE_MODE` | `standard` (flat multi-view) or `tier` (progressive) | `standard` |
| `MAX_TIER` | Cap escalation depth (1–5); 5 enables fallback, LoCoMo also accepts `--max-tier` | `4` |
| `WINDOW_SIZE` / `OVERLAP_SIZE` | LoCoMo turn-count windows ($W=40$, $O=2$) | `40` / `2` |
| `WINDOW_TOKEN_SIZE` / `USE_TOKEN_WINDOW` | Token-budget windows (1k, LongMemEval) | `1000` / `false` |
| `LOCALMEM_LLM_BASE_PORT` | First training service port | `6000` |
| `LOCALMEM_EMBEDDING_BASE_PORT` | First training embedding port | `5000` |
| `LOCALMEM_TRAINING_DB_PATH` | Per-rollout LanceDB path | `./memory_database` |

Chat services must expose the OpenAI-compatible `/v1/chat/completions`
endpoint; the training embedding service must expose `/v1/embeddings`. Never put
a real key in `config.py`, `.env.example`, shell scripts, or committed logs.

Paths such as `./lancedb` and `./outputs` resolve relative to the current
working directory — run the benchmark scripts from the repository root (or pass
`--lancedb-path`/`--save-dir`) so generated data stays inside ignored
directories. One exception: the default `qwen3-0.6b` embedding name always
resolves to `<repo>/pretrained/Qwen3-Embedding-0.6B`, regardless of the working
directory.

---

## Quick Start

Run the offline tests from the repository root after installing the core dependencies.
These use a stub embedding model and temporary databases.

```bash
python -m pytest -q
```

For a live example, copy the template if you do not already have a `.env` file.
Set the chat endpoints and model name to match your running services and
install the embedding model described in [Models and data](#models-and-data).

```bash
cp -n .env.example .env
# Edit .env before continuing.
LANCEDB_PATH=./lancedb/demo python - <<'PY'
import config
from main import LocalMemSystem
from models.memory_entry import Dialogue
system = LocalMemSystem(config, route_mode='tier')
system.add_dialogues(0, [Dialogue(dialogue_id=1, speaker='Alice',
                                   content='Alice moved to Shanghai in 2025.',
                                   timestamp='2025-01-01T10:00:00')])
system.finalize()
print(system.ask('Where did Alice move?'))
PY
```

---

## Evaluation

Install the evaluation dependencies and place the external datasets at the
[documented paths](#models-and-data). Both commands read endpoints from
`.env` and run one sample. LoCoMo uses turn windows and LongMemEval uses
token windows, overriding `USE_TOKEN_WINDOW`.

> [!WARNING]
> Benchmark runs can clear the selected memory table. Use a dedicated
> database for each benchmark and keep application data elsewhere.

```bash
python -m pip install -r requirements-eval.txt

python scripts/test_locomo10.py --route-mode tier --num-samples 1 \
  --lancedb-path ./lancedb/locomo --save-dir ./outputs/locomo

python scripts/test_long_mem_eval.py --route-mode tier --split s_cleaned \
  --num-samples 1 --lancedb-path ./lancedb/longmemeval --save-dir ./outputs/longmemeval
```

Roles can be served by one endpoint or split across several; pass each role's
URL explicitly for an ablation-style deployment. The scripts never start or stop
model services themselves. Default LoCoMo path is
`datasets/locomo/data/locomo10.json`; default LongMemEval directory is
`datasets/longmemeval-cleaned`. Use `--parallel-build` with
`--build-base-urls` to shard memory construction over several builder endpoints.
`--build-only` / `--retrieval-only` split construction from querying.

`scripts/recalc_f1.py` recomputes LoCoMo F1 scores from an existing result file,
and `scripts/memagent_eval.py` holds the shared answer-scoring helpers.

---

### Data preparation

```bash
# memory-builder JSONL -> SFT parquet
python training/sft_data_preprocess.py \
  --input-path ./datasets/memory_builder_dsv4pro_all.jsonl \
  --output-path ./datasets/simplemem_memory_builder_sft_dsv4pro_all_clean.parquet

# builder output + Memalpha -> RL JSONL
python training/rl_data_preprocess.py \
  --builder-path ./outputs/memory_builder.jsonl \
  --dataset-path ./datasets/Memalpha \
  --allow-positional-alignment \
  --output-path ./datasets/simplemem_rl_122b_qa_chunk10_filtered.jsonl
```

Prefer adding a shared `instance_id` or `sample_idx` to both files. The
positional flag is only for legacy files after verifying that both inputs use
the same sample order; without it, unmatched rows fail instead of producing
empty prompts.

`scripts/generate_tier_sft_data.py` builds Plan/GapPlan SFT data from an
existing LanceDB index and a Memalpha parquet file; see
`python scripts/generate_tier_sft_data.py --help`.

---

## Training

Both memory models use the Qwen3.5-4B architecture and are trained on 8x
NVIDIA A100-SXM4-80GB with the [slime](https://github.com/THUDM/slime) framework
(Megatron + SGLang) in bf16. The Archiver is SFT-initialized and then optimized
with GRPO; the Enquirer is trained with SFT.

```bash
bash training/localmem_sft.sh        # Archiver SFT
bash training/retrieval_sft.sh       # Enquirer SFT
bash training/localmem_grpo.sh       # Archiver GRPO
bash training/localmem_opd.sh        # preliminary Uni-GRPO / OPD study
```

The launchers require compatible checkpoints, Slime, Megatron-LM, Ray,
SGLang/vLLM services and the data files named in each script; they target the
original multi-GPU layout. Set `MEGATRON_DIR` to a compatible Megatron-LM
checkout — the launcher checks it before starting:

```bash
export MEGATRON_DIR=/path/to/Megatron-LM
export PYTHONPATH="$PWD:$PWD/slime:$MEGATRON_DIR${PYTHONPATH:+:$PYTHONPATH}"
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

### Reproducing the reported numbers

The paper's main results use the Qwen3.5-4B SFT+GRPO Archiver and the Qwen3.5-4B
SFT Enquirer with a frozen Qwen3.5-122B-A10B-FP8 judge/answer model. The
retrieval settings reported in the paper are the defaults in
`core/tier_retriever.py` and `config.py`; LoCoMo results are averaged over three
independent runs.

---

## Citation

If you find LocalMem useful in your research or applications, please consider
citing it by the following BibTeX entry.

```bibtex
@inproceedings{ouyang2027localmem,
  title   = {LocalMem: Learning to Archive and Retrieve Long-Term Memory for LLM Agents},
  author  = {Ouyang, Bin and Zhu, Lianghui and Jia, Ruting and Wang, Shikang and
             Shen, Haocheng and Ran, Longjin and Liu, Wenyu and Wang, Xinggang},
  booktitle = {International Conference on Learning Representations},
  year    = {2027}
}
```

## Acknowledgement

Parts of the memory implementation are modified from
[aiming-lab/SimpleMem](https://github.com/aiming-lab/SimpleMem). The training
stack vendors [THUDM/slime](https://github.com/THUDM/slime).
Thanks to the maintainers of these projects.
