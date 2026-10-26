"""
LongMemEval Dataset Test for LocalMem System
Tests retrieval time, token usage, and answer quality on LongMemEval-Cleaned.

Output: JSONL file compatible with LongMemEval/src/evaluation/evaluate_qa.py
"""

import sys

import json
import os
import re
from pathlib import Path
import time
from collections import Counter, defaultdict
from typing import List, Optional

# Allow ``python scripts/test_long_mem_eval.py`` from the repository root
# without requiring users to set PYTHONPATH first. Imports below intentionally
# follow the path bootstrap, hence the E402 markers.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

sys.stdout.reconfigure(line_buffering=True)

import config  # noqa: E402
from main import LocalMemSystem  # noqa: E402
from models.memory_entry import Dialogue  # noqa: E402


def _client_tokens(client) -> tuple:
    """Return (input_tokens, output_tokens) for an LLM client if it tracks them."""
    if client is None:
        return 0, 0
    inp = getattr(client, "_input_tokens", None)
    out = getattr(client, "_output_tokens", None)
    if inp is None or out is None:
        return 0, 0
    return inp, out


def _snapshot_tokens(clients) -> tuple:
    """Sum input/output tokens across a list of clients, deduplicating by id."""
    seen = set()
    total_in = total_out = 0
    for c in clients:
        if c is None or id(c) in seen:
            continue
        seen.add(id(c))
        i, o = _client_tokens(c)
        total_in += i
        total_out += o
    return total_in, total_out


def load_longmemeval_dataset(file_path: str) -> List[dict]:
    """Load LongMemEval dataset from a JSON file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at {file_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} entries from {file_path}")

    n_abstention = sum(1 for e in data if "_abs" in e.get("question_id", ""))
    if n_abstention > 0:
        print(f"  (including {n_abstention} abstention entries)")

    type_counts = defaultdict(int)
    for e in data:
        type_counts[e.get("question_type", "unknown")] += 1
    print("  Question type distribution:")
    for t, c in sorted(type_counts.items()):
        print(f"    {t}: {c}")

    return data


_TS_RE = re.compile(r"(\d{4})/(\d{2})/(\d{2}).*?(\d{2}):(\d{2})")


def parse_longmemeval_date(date_str: str):
    """Parse a LongMemEval date string into a datetime object, or None on failure."""
    m = _TS_RE.match(date_str)
    if not m:
        return None
    from datetime import datetime

    try:
        return datetime(int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5]))
    except ValueError:
        return None


def normalize_timestamp(date_str: str) -> Optional[str]:
    """
    Convert LongMemEval date format to ISO-like timestamp.
    "2023/04/10 (Mon) 17:50" → "2023-04-10T17:50:00"
    Returns None if parsing fails (so callers can leave the field unset rather
    than storing a non-ISO string that breaks SQL time-range comparisons).
    """
    dt = parse_longmemeval_date(date_str)
    if dt is None:
        return None
    return dt.strftime("%Y-%m-%dT%H:%M:00")


def convert_to_dialogues(entry: dict, user_only: bool = False) -> List[Dialogue]:
    """
    Convert a LongMemEval entry into Dialogue objects.
    Sessions are sorted by parsed datetime (not raw string, which would misorder
    same-day sessions with different weekday names), turns within each session preserved.
    """
    from datetime import datetime

    dialogues = []
    dialogue_id = 1

    session_triples = list(
        zip(
            entry["haystack_dates"],
            entry["haystack_session_ids"],
            entry["haystack_sessions"],
        )
    )

    # Sort by parsed datetime; fall back to a far-future sentinel so unparseable
    # dates go to the end deterministically rather than crashing.
    FAR_FUTURE = datetime.max
    session_triples.sort(key=lambda x: parse_longmemeval_date(x[0]) or FAR_FUTURE)

    for s_idx, (date_str, session_id, turns) in enumerate(session_triples):
        ts = normalize_timestamp(date_str)
        for t_idx, turn in enumerate(turns):
            if user_only and turn.get("role") != "user":
                continue
            dialogue = Dialogue(
                dialogue_id=dialogue_id,
                speaker=turn["role"],
                content=turn["content"],
                timestamp=ts,
            )
            dialogues.append(dialogue)
            dialogue_id += 1

    return dialogues


class LongMemEvalTester:
    """Test LocalMem system on LongMemEval dataset."""

    def __init__(
        self,
        system: LocalMemSystem,
        dataset_path: str,
        test_workers: int = None,
        base_lancedb_path: str = None,
        user_only: bool = False,
    ):
        self.system = system
        self.dataset_path = Path(dataset_path)
        self.test_workers = test_workers
        self.base_lancedb_path = base_lancedb_path
        self.user_only = user_only

        self.retrieval_times = []
        self.answer_times = []
        self.total_times = []

        self.build_input_tokens = []
        self.build_output_tokens = []
        self.retrieval_input_tokens = []
        self.retrieval_output_tokens = []
        self.answer_input_tokens = []
        self.answer_output_tokens = []
        self.tiers = []

    def _get_sample_db_path(self, sample_idx: int) -> str:
        base = self.base_lancedb_path or config.LANCEDB_PATH
        return os.path.join(base, f"lme_sample_{sample_idx}")

    def build_all_memories(
        self,
        num_samples: int = None,
        start_index: int = 0,
        end_index: int = None,
        build_token_file: str = "longmemeval_build_tokens.json",
    ):
        """Build memories for all entries and persist to per-sample LanceDB directories.

        Sharding: `start_index`/`end_index` select a global slice of the dataset
        (global entry indices are preserved so that retrieval-only `run_test`
        reads the same `lme_sample_{entry_idx}` DB paths). Idempotent resume:
        an entry is skipped if its DB directory already exists.
        """
        print("\n" + "=" * 80)
        print(" Memory Building Phase".center(80))
        print("=" * 80 + "\n")

        all_entries = self.load_dataset(limit=num_samples)
        total = len(all_entries)
        end_index = total if end_index is None else min(end_index, total)

        # Reuse the embedding model already loaded on self.system across all
        # per-entry LocalMemSystem instances below. Every entry gets its own
        # LanceDB directory/system, but the (GPU-resident, flash-attention)
        # Qwen3 embedding model is identical fixed weights for every entry,
        # so sharing the instance only skips redundant reloads - it does not
        # change any embedding, retrieval, or answer output.
        shared_embedding_model = getattr(self.system, "embedding_model", None)

        skipped = 0
        processed = 0
        for entry_idx, entry in enumerate(all_entries):
            if entry_idx < start_index or entry_idx >= end_index:
                continue

            sample_db_path = self._get_sample_db_path(entry_idx)
            if os.path.exists(sample_db_path):
                print(f"\n{'=' * 80}")
                print(f"Entry {entry_idx} ({entry['question_id']}) already built, skipping")
                print(f"{'=' * 80}")
                skipped += 1
                continue

            print(f"\n{'=' * 80}")
            print(f"Building memories for Entry {entry_idx} ({entry['question_id']})")
            print(f"{'=' * 80}")

            dialogues = convert_to_dialogues(entry, user_only=self.user_only)
            print(f"Adding {len(dialogues)} dialogues to memory (db_path={sample_db_path})...")

            sample_system = LocalMemSystem(
                config,
                db_path=sample_db_path,
                clear_db=True,
                enable_parallel_processing=getattr(config, "ENABLE_PARALLEL_PROCESSING", True),
                enable_parallel_retrieval=getattr(config, "ENABLE_PARALLEL_RETRIEVAL", True),
                embedding_model=shared_embedding_model,
            )

            build_clients = [getattr(sample_system, "memory_builder_llm_client", None)]
            b_in_before, b_out_before = _snapshot_tokens(build_clients)
            add_start = time.time()
            sample_system.add_dialogues(entry_idx, dialogues)
            sample_system.finalize()
            add_time = time.time() - add_start
            b_in_after, b_out_after = _snapshot_tokens(build_clients)
            build_in = b_in_after - b_in_before
            build_out = b_out_after - b_out_before
            self.build_input_tokens.append(build_in)
            self.build_output_tokens.append(build_out)
            print(f"Entry {entry_idx} memory building time: {add_time:.2f}s")
            print(f"  Build tokens: in={build_in} out={build_out}")

            del sample_system
            processed += 1

        print("\n" + "=" * 80)
        print(
            f" Memory building complete! slice=[{start_index},{end_index}) "
            f"processed={processed} skipped={skipped} (total={total}).".center(80)
        )
        print("=" * 80 + "\n")

        n_b = len(self.build_input_tokens)
        if n_b:
            tot_b_in = sum(self.build_input_tokens)
            tot_b_out = sum(self.build_output_tokens)
            print("Build Token Statistics:")
            print(f"  Avg per entry: in={tot_b_in / n_b:.0f} out={tot_b_out / n_b:.0f}")
            print(f"  Total: in={tot_b_in} out={tot_b_out} | overall={tot_b_in + tot_b_out}")

            with open(build_token_file, "w") as f:
                json.dump(
                    {
                        "num_entries": n_b,
                        "slice": [start_index, end_index],
                        "build_input_tokens": tot_b_in,
                        "build_output_tokens": tot_b_out,
                        "total_tokens": tot_b_in + tot_b_out,
                        "per_entry": [
                            {"build_input_tokens": i, "build_output_tokens": o}
                            for i, o in zip(self.build_input_tokens, self.build_output_tokens)
                        ],
                    },
                    f,
                    indent=2,
                )
            print(f"Build token stats saved to {build_token_file}")

    def _load_checkpoint(self, checkpoint_file: str) -> dict:
        if os.path.exists(checkpoint_file):
            with open(checkpoint_file) as f:
                return json.load(f)
        return {"completed_indices": [], "results": []}

    def _save_checkpoint(self, checkpoint_file: str, completed_indices: list, results: list):
        os.makedirs(os.path.dirname(checkpoint_file) or ".", exist_ok=True)
        with open(checkpoint_file, "w") as f:
            json.dump(
                {"completed_indices": completed_indices, "results": results},
                f,
                indent=2,
            )

    def load_dataset(self, limit: int = None) -> List[dict]:
        entries = load_longmemeval_dataset(self.dataset_path)
        if limit:
            entries = entries[:limit]
            print(f"Limited to {limit} entries")
        return entries

    def _process_single_question(self, entry: dict, entry_idx: int) -> dict:
        question = entry["question"]
        question_id = entry["question_id"]
        question_type = entry.get("question_type", "unknown")
        question_date = entry.get("question_date", "")
        is_abstention = "_abs" in question_id

        # Build the question used for retrieval: keep it clean (no abstention
        # instruction prefix) so it does not corrupt query analysis / planning.
        if question_date:
            retrieval_question = f"Current date: {question_date}. {question}"
        else:
            retrieval_question = question

        # The abstention instruction is only appended to the question handed to
        # the answer generator, not to the retrieval query.
        answer_question = retrieval_question
        if is_abstention:
            answer_question = (
                "If the answer cannot be found in the provided context, "
                "you must explicitly state that the information is not available "
                "in the conversation history. "
                f"Question: {retrieval_question}"
            )

        print(f"\n[Entry {entry_idx}] [{question_type}] {question_id}")
        print(f"  Q: {question}")

        retrieval_clients = [
            getattr(self.system, "retrieval_llm_client", None),
            getattr(self.system, "judge_llm_client", None),
        ]
        ret_in_before, ret_out_before = _snapshot_tokens(retrieval_clients)

        retrieval_start = time.time()
        contexts = self.system.hybrid_retriever.retrieve(retrieval_question)
        retrieval_time = time.time() - retrieval_start

        ret_in_after, ret_out_after = _snapshot_tokens(retrieval_clients)
        ret_in = ret_in_after - ret_in_before
        ret_out = ret_out_after - ret_out_before

        # TierRetriever variants (tier_v2/v4 etc.) produce the final answer
        # inside the retrieval phase via the Judge and expose it as last_answer.
        # Mirror main.py:ask() and short-circuit AnswerGenerator when present.
        last_answer = getattr(self.system.hybrid_retriever, "last_answer", None)
        answer_clients = [getattr(self.system, "llm_client", None)]
        ans_in_before, ans_out_before = _snapshot_tokens(answer_clients)
        answer_start = time.time()
        if last_answer is not None:
            answer = last_answer
        else:
            allow_no_context = (
                hasattr(self.system.hybrid_retriever, "last_route")
                and self.system.hybrid_retriever.last_route == "SKIP"
            )
            answer = self.system.answer_generator.generate_answer(
                answer_question, contexts, allow_no_context=allow_no_context
            )
        answer_time = time.time() - answer_start
        ans_in_after, ans_out_after = _snapshot_tokens(answer_clients)
        ans_in = ans_in_after - ans_in_before
        ans_out = ans_out_after - ans_out_before

        total_time = retrieval_time + answer_time

        self.retrieval_times.append(retrieval_time)
        self.answer_times.append(answer_time)
        self.total_times.append(total_time)
        self.retrieval_input_tokens.append(ret_in)
        self.retrieval_output_tokens.append(ret_out)
        self.answer_input_tokens.append(ans_in)
        self.answer_output_tokens.append(ans_out)

        tier = getattr(self.system.hybrid_retriever, "last_tier", "") or "UNKNOWN"
        self.tiers.append(tier)

        print(f"  Retrieved: {len(contexts)} memory entries")
        print(f"  Retrieval time: {retrieval_time:.3f}s")
        print(f"  Answer time: {answer_time:.3f}s")
        print(f"  Total time: {total_time:.3f}s")
        print(
            f"  Retrieval tokens: in={ret_in} out={ret_out} | Answer tokens: in={ans_in} out={ans_out} | Tier: {tier}"
        )
        print(f"  Answer: {answer}")

        return {
            "question_id": question_id,
            "hypothesis": answer,
            "question_type": question_type,
            "is_abstention": is_abstention,
            "retrieval_time": retrieval_time,
            "answer_time": answer_time,
            "total_time": total_time,
            "num_retrieved": len(contexts),
            "retrieval_input_tokens": ret_in,
            "retrieval_output_tokens": ret_out,
            "answer_input_tokens": ans_in,
            "answer_output_tokens": ans_out,
            "tier": tier,
        }

    def test_entry(
        self,
        entry: dict,
        entry_idx: int,
        retrieval_only: bool = False,
    ):
        print(f"\n{'=' * 80}")
        print(f"Testing Entry {entry_idx} ({entry['question_id']})")
        print(f"{'=' * 80}")

        build_in = build_out = 0
        if not retrieval_only:
            dialogues = convert_to_dialogues(entry, user_only=self.user_only)
            print(f"Adding {len(dialogues)} dialogues to memory...")

            build_clients = [getattr(self.system, "memory_builder_llm_client", None)]
            b_in_before, b_out_before = _snapshot_tokens(build_clients)
            add_start = time.time()
            self.system.add_dialogues(entry_idx, dialogues)
            self.system.finalize()
            add_time = time.time() - add_start
            b_in_after, b_out_after = _snapshot_tokens(build_clients)
            build_in = b_in_after - b_in_before
            build_out = b_out_after - b_out_before
            print(f"Memory building time: {add_time:.2f}s")
            print(f"  Build tokens: in={build_in} out={build_out}")
        else:
            print("Skipping memory building (retrieval_only mode)")

        result = self._process_single_question(entry, entry_idx)
        result["build_input_tokens"] = build_in
        result["build_output_tokens"] = build_out
        return [result]

    def run_test(
        self,
        num_samples: int = None,
        save_results: bool = True,
        result_file: str = "longmemeval_test_results.json",
        resume: bool = False,
        checkpoint_file: str = "longmemeval_checkpoint.json",
        retrieval_only: bool = False,
    ):
        print("\n" + "=" * 80)
        mode_label = "Retrieval-Only" if retrieval_only else "Full Pipeline"
        print(f" LocalMem LongMemEval Test ({mode_label})".center(80))
        print("=" * 80 + "\n")

        checkpoint = {"completed_indices": [], "results": []}
        if resume:
            checkpoint = self._load_checkpoint(checkpoint_file)
            print(f"Resuming from checkpoint: {len(checkpoint['completed_indices'])} entries already completed")

        completed_indices = set(checkpoint["completed_indices"])
        all_results = list(checkpoint["results"])

        entries = self.load_dataset(limit=num_samples)
        total_entries = len(entries)

        # Reuse the embedding model already loaded on self.system across all
        # per-entry LocalMemSystem instances created below in retrieval_only
        # mode (see build_all_memories for rationale: identical fixed weights,
        # no effect on output, avoids reloading the model once per entry).
        shared_embedding_model = getattr(self.system, "embedding_model", None)

        for entry_idx, entry in enumerate(entries):
            if entry_idx in completed_indices:
                print(f"Skipping entry {entry_idx} (already completed)")
                continue

            try:
                if retrieval_only:
                    sample_db_path = self._get_sample_db_path(entry_idx)
                    if not os.path.exists(sample_db_path):
                        print(f"WARNING: LanceDB not found for entry {entry_idx} at {sample_db_path}, skipping")
                        continue

                    sample_system = LocalMemSystem(
                        config,
                        db_path=sample_db_path,
                        clear_db=False,
                        enable_parallel_processing=False,
                        enable_parallel_retrieval=getattr(config, "ENABLE_PARALLEL_RETRIEVAL", True),
                        embedding_model=shared_embedding_model,
                    )
                    original_system = self.system
                    self.system = sample_system
                    try:
                        entry_results = self.test_entry(
                            entry,
                            entry_idx,
                            retrieval_only=True,
                        )
                    finally:
                        self.system = original_system
                        del sample_system
                else:
                    self.system.vector_store.clear()
                    # Reset memory builder state so previous_entries /
                    # dialogue_buffer / processed_count from the prior sample do
                    # not leak into this one (previous_entries is injected into
                    # the extraction prompt and would contaminate memories).
                    if hasattr(self.system, "reset_for_new_conversation"):
                        self.system.reset_for_new_conversation()
                    entry_results = self.test_entry(entry, entry_idx)
            except Exception as e:
                print(f"ERROR on entry {entry_idx} ({entry.get('question_id', '?')}): {e}")
                entry_results = [
                    {
                        "question_id": entry.get("question_id", "unknown"),
                        "hypothesis": "",
                        "error": f"{type(e).__name__}: {e}",
                    }
                ]

            all_results.extend(entry_results)
            completed_indices.add(entry_idx)

            self._save_checkpoint(checkpoint_file, list(completed_indices), all_results)

        print("\n" + "=" * 80)
        print(" Test Summary".center(80))
        print("=" * 80 + "\n")

        # Derive timing statistics from all_results (which include resumed
        # entries) rather than only self.*_times (which only cover this run).
        # This keeps the summary consistent with detailed_results after resume.
        timed_results = [r for r in all_results if "retrieval_time" in r and "answer_time" in r and "total_time" in r]
        if timed_results:
            ret_times = [r["retrieval_time"] for r in timed_results]
            ans_times = [r["answer_time"] for r in timed_results]
            tot_times = [r["total_time"] for r in timed_results]
            avg_ret = sum(ret_times) / len(ret_times)
            avg_ans = sum(ans_times) / len(ans_times)
            avg_tot = sum(tot_times) / len(tot_times)
            print("Timing Statistics:")
            print(f"  Average retrieval time: {avg_ret:.3f}s")
            print(f"  Average answer time: {avg_ans:.3f}s")
            print(f"  Average total time: {avg_tot:.3f}s")
            print(f"  Total retrieval time: {sum(ret_times):.2f}s")
            print(f"  Total answer time: {sum(ans_times):.2f}s")
            print(f"  (covering {len(timed_results)}/{len(all_results)} results with timing data)")
        else:
            avg_ret = avg_ans = avg_tot = 0
            print("Timing Statistics: No questions were processed.")

        # Token + Tier statistics derived from all_results (resume-safe).
        token_results = [r for r in all_results if "retrieval_input_tokens" in r]
        n_tok = len(token_results)
        if n_tok:

            def _sum(key):
                return sum(r.get(key, 0) for r in token_results)

            def _avg(key):
                return _sum(key) / n_tok

            build_in = _sum("build_input_tokens")
            build_out = _sum("build_output_tokens")
            ret_in = _sum("retrieval_input_tokens")
            ret_out = _sum("retrieval_output_tokens")
            ans_in = _sum("answer_input_tokens")
            ans_out = _sum("answer_output_tokens")
            tot_in = build_in + ret_in + ans_in
            tot_out = build_out + ret_out + ans_out

            print("\nToken Statistics:")
            print(
                f"  Build    : avg in={_avg('build_input_tokens'):.0f} out={_avg('build_output_tokens'):.0f} | total in={build_in} out={build_out}"
            )
            print(
                f"  Retrieval: avg in={_avg('retrieval_input_tokens'):.0f} out={_avg('retrieval_output_tokens'):.0f} | total in={ret_in} out={ret_out}"
            )
            print(
                f"  Answer   : avg in={_avg('answer_input_tokens'):.0f} out={_avg('answer_output_tokens'):.0f} | total in={ans_in} out={ans_out}"
            )
            print(f"  GRAND    : total in={tot_in} out={tot_out} | overall={tot_in + tot_out}")
            print(f"  (covering {n_tok}/{len(all_results)} results with token data)")
        else:
            build_in = build_out = ret_in = ret_out = ans_in = ans_out = tot_in = tot_out = 0
            print("\nToken Statistics: No token data available.")

        # Tier distribution (count only; no runtime f1).
        tier_results = [r for r in all_results if r.get("tier")]
        if tier_results:
            tier_counts = Counter(r["tier"] for r in tier_results)
            n_tier = len(tier_results)
            print("\nTier Distribution:")
            for tier_name in sorted(tier_counts):
                c = tier_counts[tier_name]
                print(f"  {tier_name}: {c} ({100.0 * c / n_tier:.1f}%)")
            print(f"  (covering {n_tier}/{len(all_results)} results with tier data)")
        else:
            tier_counts = Counter()
            print("\nTier Distribution: No tier data available.")

        if save_results:
            base, _ = os.path.splitext(result_file)
            jsonl_path = base + ".jsonl"
            os.makedirs(os.path.dirname(jsonl_path) or ".", exist_ok=True)

            with open(jsonl_path, "w") as f:
                for r in all_results:
                    f.write(json.dumps({"question_id": r["question_id"], "hypothesis": r["hypothesis"]}) + "\n")
            print(f"\nJSONL results saved to {jsonl_path}")
            print(
                f"  → Evaluate with: python LongMemEval/src/evaluation/evaluate_qa.py gpt-4o {jsonl_path} <ref_file>"
            )

            summary_path = result_file
            with open(summary_path, "w") as f:
                json.dump(
                    {
                        "summary": {
                            "num_entries": total_entries,
                            "num_questions": len(all_results),
                            "num_timed": len(timed_results),
                            "avg_retrieval_time": avg_ret,
                            "avg_answer_time": avg_ans,
                            "avg_total_time": avg_tot,
                            "token_stats": {
                                "num_with_tokens": n_tok,
                                "build_input_tokens": build_in,
                                "build_output_tokens": build_out,
                                "retrieval_input_tokens": ret_in,
                                "retrieval_output_tokens": ret_out,
                                "answer_input_tokens": ans_in,
                                "answer_output_tokens": ans_out,
                                "total_input_tokens": tot_in,
                                "total_output_tokens": tot_out,
                                "total_tokens": tot_in + tot_out,
                            },
                            "tier_distribution": dict(tier_counts),
                        },
                        "detailed_results": all_results,
                    },
                    f,
                    indent=2,
                )
            print(f"Summary saved to {summary_path}")

            tier_path = os.path.splitext(result_file)[0] + "_tier_stats.json"
            with open(tier_path, "w") as f:
                json.dump(
                    {
                        "num_results": len(tier_results),
                        "tier_distribution": dict(tier_counts),
                    },
                    f,
                    indent=2,
                )
            print(f"Tier stats saved to {tier_path}")

        print("\n" + "=" * 80)
        print(" Test Complete!".center(80))
        print("=" * 80 + "\n")

        return all_results


def _run_parallel_build(args):
    """Spawn one build subprocess per base URL, each handling a dataset shard.

    Each shard keeps global entry indices (so retrieval-only reads the same
    lme_sample_{idx} DB paths) and skips entries whose DB already exists.
    """
    import math
    import subprocess
    import sys

    if not args.build_base_urls:
        print("ERROR: --parallel-build requires --build-base-urls")
        return

    # Determine the total number of entries to shard (cheap dataset load).
    split_file_map = {
        "oracle": "longmemeval_oracle.json",
        "s_cleaned": "longmemeval_s_cleaned.json",
        "m_cleaned": "longmemeval_m_cleaned.json",
    }
    dataset_path = os.path.join(args.dataset_dir, split_file_map[args.split])
    total = len(load_longmemeval_dataset(dataset_path))
    if args.num_samples:
        total = min(total, args.num_samples)

    base_urls = args.build_base_urls
    n = len(base_urls)
    shard_size = math.ceil(total / n)
    print(f"\nParallel build: {total} entries across {n} shards (shard_size={shard_size})")

    common = [
        sys.executable,
        __file__,
        "--build-only",
        "--split",
        args.split,
        "--dataset-dir",
        args.dataset_dir,
        "--lancedb-path",
        config.LANCEDB_PATH,
    ]
    if args.save_dir:
        common += ["--save-dir", args.save_dir]
    if args.user_only:
        common.append("--user-only")

    procs = []
    shards = []
    for k, url in enumerate(base_urls):
        s = k * shard_size
        e = min((k + 1) * shard_size, total)
        if s >= e:
            continue
        shard_token_file = (
            f"longmemeval_build_tokens_{s}_{e}.json"
            if not args.save_dir
            else os.path.join(args.save_dir, f"build_tokens_{s}_{e}.json")
        )
        cmd = common + [
            "--start-index",
            str(s),
            "--end-index",
            str(e),
            "--memory-builder-openai-base-url",
            url,
            "--build-token-file",
            shard_token_file,
        ]
        print(f"  Shard {k}: entries [{s}, {e}) → {url}")
        procs.append(subprocess.Popen(cmd))
        shards.append((s, e, shard_token_file, url))

    rc = [p.wait() for p in procs]
    print("\nParallel build finished:")
    for (s, e, tf, url), code in zip(shards, rc):
        status = "OK" if code == 0 else f"FAILED(rc={code})"
        print(f"  Shard [{s}, {e}) {url}: {status}")

    if any(c != 0 for c in rc):
        print("WARNING: some shards failed; check their logs and re-run them.")
        return

    # Aggregate per-shard build token stats.
    agg_in = agg_out = 0
    agg_entries = 0
    per_shard = []
    for s, e, tf, url in shards:
        if os.path.exists(tf):
            with open(tf) as f:
                d = json.load(f)
            agg_in += d.get("build_input_tokens", 0)
            agg_out += d.get("build_output_tokens", 0)
            agg_entries += d.get("num_entries", 0)
            per_shard.append(
                {
                    "range": [s, e],
                    "base_url": url,
                    "num_entries": d.get("num_entries", 0),
                    "build_input_tokens": d.get("build_input_tokens", 0),
                    "build_output_tokens": d.get("build_output_tokens", 0),
                }
            )

    agg_path = (
        "longmemeval_build_tokens_aggregated.json"
        if not args.save_dir
        else os.path.join(args.save_dir, "build_tokens_aggregated.json")
    )
    with open(agg_path, "w") as f:
        json.dump(
            {
                "num_entries": agg_entries,
                "build_input_tokens": agg_in,
                "build_output_tokens": agg_out,
                "total_tokens": agg_in + agg_out,
                "num_shards": len(shards),
                "per_shard": per_shard,
            },
            f,
            indent=2,
        )
    print(f"Aggregated build token stats saved to {agg_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Test LocalMem on LongMemEval dataset")
    parser.add_argument(
        "--split",
        type=str,
        default="s_cleaned",
        choices=["oracle", "s_cleaned", "m_cleaned"],
        help="LongMemEval split to use",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="datasets/longmemeval-cleaned",
        help="Directory containing LongMemEval JSON files",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of entries to test (default: all)",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not save results to file")
    parser.add_argument(
        "--result-file",
        type=str,
        default="longmemeval_test_results.json",
        help="Path to the result file",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint",
    )
    parser.add_argument(
        "--checkpoint-file",
        type=str,
        default="longmemeval_checkpoint.json",
        help="Checkpoint file for resume",
    )
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Only build memories and persist to LanceDB, skip retrieval & answering",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Global start index (inclusive) for build sharding",
    )
    parser.add_argument(
        "--end-index",
        type=int,
        default=None,
        help="Global end index (exclusive) for build sharding",
    )
    parser.add_argument(
        "--build-token-file",
        type=str,
        default="longmemeval_build_tokens.json",
        help="Output file for per-shard build token stats",
    )
    parser.add_argument(
        "--parallel-build",
        action="store_true",
        help="Spawn one subprocess per --build-base-urls to build shards in parallel",
    )
    parser.add_argument(
        "--build-base-urls",
        nargs="+",
        default=None,
        help="List of Memory-Builder base URLs; one per parallel build shard",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Only run retrieval+answering using existing LanceDB, skip memory building",
    )
    parser.add_argument(
        "--user-only",
        action="store_true",
        help="Only feed user turns into memory (skip assistant turns)",
    )

    parser.add_argument(
        "--openai-base-url",
        type=str,
        default=None,
        help="Base URL for OpenAI API calls",
    )
    parser.add_argument(
        "--lancedb-path",
        type=str,
        default=None,
        help="Path to LanceDB database",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Directory to save intermediate files",
    )
    parser.add_argument(
        "--memory-builder-openai-base-url",
        type=str,
        default=None,
        help="Base URL of Memory Builder",
    )
    parser.add_argument(
        "--retrieval-openai-base-url",
        type=str,
        default=None,
        help="Base URL of Retriever",
    )
    parser.add_argument(
        "--retrieval-judge-openai-base-url",
        type=str,
        default=None,
        help="Base URL of Judge",
    )
    parser.add_argument(
        "--llm-judge-openai-base-url",
        type=str,
        default=None,
        help="Base URL of LLM Judge",
    )
    parser.add_argument(
        "--route-mode",
        type=str,
        default=None,
        choices=("standard", "tier"),
        help="Override ROUTE_MODE config (standard/tier)",
    )

    args = parser.parse_args()

    config.USE_TOKEN_WINDOW = True
    if args.memory_builder_openai_base_url is not None:
        config.MEMORY_BUILDER_BASE_URL = args.memory_builder_openai_base_url
    if args.retrieval_openai_base_url is not None:
        config.RETRIEVAL_BASE_URL = args.retrieval_openai_base_url
    if args.retrieval_judge_openai_base_url:
        config.RETRIEVAL_JUDGE_BASE_URL = args.retrieval_judge_openai_base_url

    if args.route_mode:
        config.ROUTE_MODE = args.route_mode

    if args.openai_base_url:
        config.OPENAI_BASE_URL = args.openai_base_url

    if args.lancedb_path:
        config.LANCEDB_PATH = args.lancedb_path

    if args.llm_judge_openai_base_url:
        config.JUDGE_BASE_URL = args.llm_judge_openai_base_url

    result_file = args.result_file
    checkpoint_file = args.checkpoint_file
    if args.save_dir:
        config.SAVE_DIR = args.save_dir
        os.makedirs(args.save_dir, exist_ok=True)
        result_file = os.path.join(config.SAVE_DIR, args.result_file)
        checkpoint_file = os.path.join(config.SAVE_DIR, args.checkpoint_file)

    build_only = args.build_only
    retrieval_only = args.retrieval_only

    if build_only and retrieval_only:
        print("ERROR: --build-only cannot be used with --retrieval-only")
        return

    split_file_map = {
        "oracle": "longmemeval_oracle.json",
        "s_cleaned": "longmemeval_s_cleaned.json",
        "m_cleaned": "longmemeval_m_cleaned.json",
    }
    dataset_path = os.path.join(args.dataset_dir, split_file_map[args.split])
    if not os.path.isfile(dataset_path):
        parser.error(f"LongMemEval split not found: {dataset_path}. Pass --dataset-dir with the benchmark files.")
    print(f"Using split: {args.split} → {dataset_path}")

    def _make_system(clear_db, enable_parallel_processing, enable_parallel_retrieval):
        return LocalMemSystem(
            config,
            clear_db=clear_db,
            route_mode=args.route_mode,
            enable_parallel_processing=enable_parallel_processing,
            enable_parallel_retrieval=enable_parallel_retrieval,
        )

    def _make_tester(system):
        return LongMemEvalTester(
            system,
            dataset_path,
            test_workers=None,
            base_lancedb_path=config.LANCEDB_PATH,
            user_only=args.user_only,
        )

    if build_only:
        if args.parallel_build:
            _run_parallel_build(args)
            return

        print("Initializing LocalMem system (build-only mode)...")
        system = _make_system(clear_db=False, enable_parallel_processing=True, enable_parallel_retrieval=True)
        tester = _make_tester(system)
        tester.build_all_memories(
            num_samples=args.num_samples,
            start_index=args.start_index,
            end_index=args.end_index,
            build_token_file=args.build_token_file,
        )
        return

    if retrieval_only:
        print("Initializing LocalMem system (retrieval-only mode)...")
        system = _make_system(clear_db=False, enable_parallel_processing=False, enable_parallel_retrieval=True)
    else:
        print("Initializing LocalMem system...")
        system = _make_system(clear_db=True, enable_parallel_processing=True, enable_parallel_retrieval=True)

    tester = _make_tester(system)

    tester.run_test(
        num_samples=args.num_samples,
        save_results=not args.no_save,
        result_file=result_file,
        resume=args.resume,
        checkpoint_file=checkpoint_file,
        retrieval_only=retrieval_only,
    )


if __name__ == "__main__":
    import random

    import numpy as np

    np.random.seed(42)
    random.seed(42)

    try:
        import torch
    except ImportError:
        pass
    else:
        torch.manual_seed(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    main()
