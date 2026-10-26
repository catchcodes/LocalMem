# Third-Party Notices

LocalMem's own code is distributed under the MIT License (see `LICENSE`).
This file lists third-party components and data referenced or vendored by this
repository, with their license status. Review each entry before redistributing
the repository or any derived artifacts (including model checkpoints).

## Vendored code

### Slime (`slime/`)

- Upstream: https://github.com/THUDM/slime
- License: Apache License 2.0 — the upstream license file is retained at
  `slime/LICENSE`. The vendored copy is used unmodified except for the
  integration scripts under `training/`, which are LocalMem's own files.
- The upstream repository carries its own attribution headers in individual
  files (for example, files copied from
  [volcengine/verl](https://github.com/volcengine/verl) and code attributed to
  Bytedance Ltd.). Those headers are preserved as-is.
- Slime depends on Megatron-LM (NVIDIA, Apache 2.0), SGLang (Apache 2.0),
  and Ray (Apache 2.0), which are **not** vendored here and must be installed
  separately under their own terms.

### Development skills (`slime/.agents/`, `slime/.claude/`)

Small Markdown "skill" documents shipped with the vendored Slime copy. They
describe generic Slime usage and are covered by Slime's Apache 2.0 license.

## Code adapted from other projects

- `main.py`, `training/localmem.py` — modified from
  [aiming-lab/SimpleMem](https://github.com/aiming-lab/SimpleMem) (MIT).
- `scripts/memagent_eval.py` — evaluation utilities adopted from
  [princeton-nlp/DensePhrases](https://github.com/princeton-nlp/DensePhrases)
  (`densephrases/utils/eval_utils.py`, MIT).
- `scripts/recalc_f1.py`, `training/localmem_utils.py` and the prompt texts in
  `core/prompts.py` follow the same upstream project lineage; verify against
  the upstream files before public release if you alter attribution.

## Models and datasets (not redistributed here)

The repository references, but does not bundle, the following external
resources. Each has its own license/terms; downloading or redistributing them
is the user's responsibility.

| Resource | Used by | License/terms |
| --- | --- | --- |
| Qwen3.5 model family (e.g. Qwen3.5-4B) | inference + training | Qwen license — check the model card on Hugging Face |
| Qwen3-Embedding-0.6B | local embedding model | Apache 2.0 per upstream model card |
| all-MiniLM-L6-v2 | optional fallback embedding | Apache 2.0 |
| LoCoMo (`datasets/locomo`) | `scripts/test_locomo10.py` | **CC BY-NC 4.0** (non-commercial). See `datasets/locomo/LICENSE.txt` |
| LongMemEval-cleaned (`datasets/longmemeval-cleaned`) | `scripts/test_long_mem_eval.py` | MIT per dataset card (see `README.md` in that directory) |
| Memalpha, Mem-Gallery, MemEye | RL/SFT data preparation | verify each upstream dataset card |
| Megatron-LM | training backend | Apache 2.0 (external checkout) |

**Note on the LoCoMo license:** CC BY-NC 4.0 forbids commercial use. If you
redistribute this repository together with the LoCoMo data, ensure that use of
the dataset remains non-commercial and that attribution requirements are met.
