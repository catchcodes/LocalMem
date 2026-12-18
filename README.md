<div align="center">
<h1>LocalMem</h1>
<h3>Learning to Archive and Retrieve Long-Term Memory for LLM Agents</h3>

[Bin Ouyang](https://github.com/catchcodes)<sup>1,\*</sup>, [Lianghui Zhu](https://github.com/Unrealluver)<sup>1,\*</sup>, Ruting Jia<sup>1</sup>, Shikang Wang<sup>1</sup>, [Haocheng Shen](https://scholar.google.com/citations?user=AfC_R58AAAAJ&hl=en)<sup>2</sup>, [Longjin Ran](https://github.com/shanren7)<sup>2</sup>, [Wenyu Liu](http://eic.hust.edu.cn/professor/liuwenyu/)<sup>1</sup>, [Xinggang Wang](https://xwcv.github.io/)<sup>1,&nbsp;📧</sup>

<sup>1</sup> Huazhong University of Science and Technology, <sup>2</sup> vivo Mobile Communication Co., Ltd

(\* equal contribution, 📧 corresponding author)

**ICLR 2027** &nbsp; · &nbsp; [📄 Paper](https://openreview.net/forum?id=H8VNDfcFds) &nbsp; · &nbsp; [🤗 Archiver](https://huggingface.co/OuyBin/LocalMem-Archiver) &nbsp; · &nbsp; [🤗 Retriever](https://huggingface.co/OuyBin/LocalMem-Retriever) &nbsp; · &nbsp; [🤗 Training Data](https://huggingface.co/datasets/OuyBin/LocalMem-Training-Data)

[Results](#results) · [Install](#install) · [Datasets](#datasets) · [Weights](#weights) · [Demo](#demo) · [Evaluation](#evaluation) · [Training](#training) · [Citation](#citation)

</div>

### News

- **`Dec. 18, 2026`** 🚀 We released the [Archiver](https://huggingface.co/OuyBin/LocalMem-Archiver), [Retriever](https://huggingface.co/OuyBin/LocalMem-Retriever) and [training data](https://huggingface.co/datasets/OuyBin/LocalMem-Training-Data) on Hugging Face.
- **`Dec. 17, 2026`** 🎉 **LocalMem has been accepted at ICLR 2027!**

## Abstract

Long-term interactive agents need external memory to retain information across interactions and recover information required by later queries.
Existing systems commonly use fixed memory-management rules and general-purpose large language models (LLMs), e.g., GPT-4o, for memory operations.
However, fixed rules often store or retrieve misaligned memory evidence, while reliance on cloud-hosted LLMs raises operating costs and privacy risks.
We present LocalMem, a plug-and-play memory-management system with separate local language models for memory construction and retrieval.
For memory construction, a 4B reinforced Memory Archiver is optimized with the proposed unified memory reward to learn what information to preserve.
For memory retrieval, a 4B SFT-trained Memory Enquirer uses progressive retrieval to acquire additional evidence only when needed, improving the accuracy-efficiency trade-off.
With Qwen3.5-122B as the frozen evidence-sufficiency and answer model, LocalMem achieves 69.3 Overall<sub>5</sub> F1 on LoCoMo10 and 81.8% LLM-as-a-Judge accuracy on LongMemEval-S. The trained 4B Archiver exceeds a prompted 122B Archiver by 4.1 Overall<sub>4</sub> F1; GRPO adds 0.49 Overall<sub>4</sub> points over SFT, and a matched-budget control shows a further 0.72-point gain from Gap-aware Planning. Additional evaluations on a compact 4B/4B configuration, Mem-Gallery, and Mem2ActBench probe compact downstream use, image-linked memory, and tool-argument recovery.

## Overview

<p align="center">
  <img src="assets/localmem_overview.png" alt="Overview of LocalMem: Store, Retrieve, Answer" width="100%">
</p>

## Results

### LoCoMo10

<p align="center">
  <img src="assets/locomo10.png" alt="LoCoMo10 Results" width="100%">
</p>

Across all five question categories, LocalMem scores **69.3 F1** with Qwen3.5-122B and **64.8 F1** with GPT-4o using the same memory without retraining.

### LongMemEval-S

LLM-as-a-Judge accuracy, following the official LongMemEval evaluation protocol:

| Method | Memory Model | Answer Model | Acc |
| --- | --- | --- | --- |
| Mem-$\alpha{}$ | Qwen3-4B | Qwen3-32B | 52.0 |
| Mem-T | Qwen3-4B | -- | 65.8 |
| LightMem | GLM-4.6 | GLM-4.6 | 73.2 |
| MemVerse | Qwen2.5-7B | GPT-5.1 | 77.0 |
| **LocalMem (Ours)** | **Qwen3.5-4B** | **Qwen3.5-122B** | **81.8** |

## Install

Use Python 3.10+ and Bash. For the [demo](#demo), skip the datasets and go straight to [Weights](#weights).

```bash
git clone https://github.com/catchcodes/LocalMem.git
cd LocalMem
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt huggingface_hub
```

## Datasets

**Training.** Download the [training data we generated for LocalMem](https://huggingface.co/datasets/OuyBin/LocalMem-Training-Data) with the Hugging Face CLI.

```bash
hf download OuyBin/LocalMem-Training-Data --repo-type dataset --local-dir ./datasets/LocalMem-Training-Data
```

**Evaluation.** Download [LoCoMo10](https://github.com/snap-research/locomo)
or [LongMemEval](https://github.com/xiaowu0162/LongMemEval) and arrange the
files as shown below. LoCoMo is licensed under CC BY-NC 4.0.

```text
datasets/
├── locomo/data/locomo10.json
└── longmemeval-cleaned/longmemeval_s_cleaned.json
```

## Weights

The [Archiver](https://huggingface.co/OuyBin/LocalMem-Archiver) builds the memory bank. The [Retriever](https://huggingface.co/OuyBin/LocalMem-Retriever) is the **Memory Enquirer** described in the paper.

```bash
hf download OuyBin/LocalMem-Archiver --local-dir ./pretrained/LocalMem-Archiver
hf download OuyBin/LocalMem-Retriever --local-dir ./pretrained/LocalMem-Retriever
hf download Qwen/Qwen3-Embedding-0.6B --local-dir ./pretrained/Qwen3-Embedding-0.6B
```

Serve the two checkpoints through OpenAI-compatible endpoints. The embedding model loads locally.

| Component | Model used in the paper | Setup |
| --- | --- | --- |
| Embeddings | Qwen3-Embedding-0.6B | Place in `pretrained/Qwen3-Embedding-0.6B` or set `EMBEDDING_MODEL` |
| Memory Archiver | Qwen3.5-4B (SFT + GRPO) | Serve at `MEMORY_BUILDER_BASE_URL` |
| Memory Enquirer | Qwen3.5-4B (SFT) | Serve at `RETRIEVAL_BASE_URL` |
| Judge and answer model | Qwen3.5-122B-A10B-FP8 | Configure the judge and answer endpoints in [`.env.example`](.env.example) |

## Demo

For a quick test, you can point all chat roles to one OpenAI-compatible service.

Copy [`.env.example`](.env.example) to `.env` and set the model names and endpoints for your services. To keep conversations private, use local endpoints for all roles.

```bash
cp -n .env.example .env
```

After editing `.env`, run this example from the repository root.

```bash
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

## Evaluation

These commands run one sample per benchmark using progressive retrieval. Use separate databases because evaluation can clear the selected memory table.

```bash
python -m pip install -r requirements-eval.txt

python scripts/test_locomo10.py --route-mode tier --num-samples 1 \
  --lancedb-path ./lancedb/locomo --save-dir ./outputs/locomo

python scripts/test_long_mem_eval.py --route-mode tier --split s_cleaned \
  --num-samples 1 --lancedb-path ./lancedb/longmemeval --save-dir ./outputs/longmemeval
```

## Training

The Archiver uses supervised fine-tuning followed by GRPO. The Enquirer uses supervised fine-tuning. See the [training guide](training/README.md) for the Slime environment, data preparation, launch commands and reproduction settings.

## Acknowledgements

Parts of the memory implementation are modified from
[aiming-lab/SimpleMem](https://github.com/aiming-lab/SimpleMem). The training
stack vendors [THUDM/slime](https://github.com/THUDM/slime).
Thanks to the maintainers of these projects.

See [Third-party notices](THIRD_PARTY_NOTICES.md) for attribution and licensing details.

## Citation

If you use LocalMem, please cite our [ICLR 2027 paper](https://openreview.net/forum?id=H8VNDfcFds).

```bibtex
@inproceedings{ouyang2027localmem,
  title   = {LocalMem: Learning to Archive and Retrieve Long-Term Memory for LLM Agents},
  author  = {Ouyang, Bin and Zhu, Lianghui and Jia, Ruting and Wang, Shikang and
             Shen, Haocheng and Ran, Longjin and Liu, Wenyu and Wang, Xinggang},
  booktitle = {International Conference on Learning Representations},
  year    = {2027}
}
```
