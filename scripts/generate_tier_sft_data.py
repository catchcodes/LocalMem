import argparse
import json
import os
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

try:
    sys.stdout.reconfigure(line_buffering=True)
except (AttributeError, ValueError):
    pass

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# Imports below intentionally follow the path bootstrap, hence E402 markers.
from scripts.memagent_eval import _extract_answer_from_response, evaluate_wrt_source  # noqa: E402

import config  # noqa: E402
from core.tier_retriever import TierRetriever  # noqa: E402
from database.vector_store import VectorStore  # noqa: E402
from utils.embedding import EmbeddingModel  # noqa: E402
from utils.llm_client import LLMClient  # noqa: E402

P1_MARKER = "intelligent retrieval planner"
R1_MARKER = "retrieval gap planner"

OUTPUT_NAMES = ("P1", "R1")
FILTERED_NAMES = ("P1_filtered", "R1_filtered")

CHECKPOINT_SAVE_INTERVAL = 20


class RecordingLLMClient:
    def __init__(self, real_client: LLMClient):
        self._client = real_client
        self.calls: List[dict] = []
        self._input_tokens = 0
        self._output_tokens = 0

    def chat_completion(self, messages, temperature=0.2, response_format=None, max_retries=3, role="default"):
        response, usage = self._client.chat_completion(
            messages,
            temperature=temperature,
            response_format=response_format,
            max_retries=max_retries,
            role=role,
        )
        if usage:
            self._input_tokens += usage.prompt_tokens or 0
            self._output_tokens += usage.completion_tokens or 0
        self.calls.append(
            {
                "messages": [dict(m) for m in messages] + [{"role": "assistant", "content": response}],
            }
        )
        return response, usage

    def extract_json(self, text):
        return self._client.extract_json(text)

    def extract_json_v2(self, text):
        return self._client.extract_json_v2(text)

    def reset_token_counters(self):
        self._client.reset_token_counters()

    @property
    def input_tokens(self):
        return self._input_tokens

    @property
    def output_tokens(self):
        return self._output_tokens


class RecordingTierRetriever:
    def __init__(self, retriever: TierRetriever):
        self._retriever = retriever
        self.calls: List[dict] = []
        self._input_tokens = 0
        self._output_tokens = 0

        self._wrapped_llm = RecordingLLMClient(retriever.llm_client)
        self._retriever.llm_client = self._wrapped_llm

        if retriever.judge_llm_client:
            self._wrapped_judge_llm = RecordingLLMClient(retriever.judge_llm_client)
            self._retriever.judge_llm_client = self._wrapped_judge_llm
        else:
            self._wrapped_judge_llm = None

    def retrieve(self, query: str):
        self.calls.clear()
        self._input_tokens = 0
        self._output_tokens = 0

        result = self._retriever.retrieve(query)

        for call in self._wrapped_llm.calls:
            self.calls.append(call)
        self._input_tokens += self._wrapped_llm.input_tokens
        self._output_tokens += self._wrapped_llm.output_tokens
        self._wrapped_llm.calls.clear()
        self._wrapped_llm._input_tokens = 0
        self._wrapped_llm._output_tokens = 0

        if self._wrapped_judge_llm:
            for call in self._wrapped_judge_llm.calls:
                self.calls.append(call)
            self._input_tokens += self._wrapped_judge_llm.input_tokens
            self._output_tokens += self._wrapped_judge_llm.output_tokens
            self._wrapped_judge_llm.calls.clear()
            self._wrapped_judge_llm._input_tokens = 0
            self._wrapped_judge_llm._output_tokens = 0

        return result

    @property
    def last_tier(self):
        return self._retriever.last_tier

    @property
    def last_status(self):
        return self._retriever.last_status


def classify_call(call: dict) -> str:
    msgs = call.get("messages", [])
    sys_content = ""
    for m in msgs:
        if m.get("role") == "system":
            sys_content = m.get("content", "")
            break
    if P1_MARKER in sys_content:
        return "P1"
    elif R1_MARKER in sys_content:
        return "R1"
    return "unknown"


def _get_system_prompt_for_data_source(data_source: str) -> str:
    if data_source == "booksum" or data_source.startswith("sum"):
        return (
            "You are a helpful assistant with access to comprehensive book summaries stored in your memory. "
            "Use the information from the provided context to answer questions about the book content. "
            "IMPORTANT: Your answer must be a compact list of keywords and key entities only. "
            "Do NOT write full sentences or narrative summaries. "
            "Output should be comma-separated phrases (e.g., characters, places, events, themes). "
            "Be as exhaustive as possible while staying in keyword form."
        )
    elif "icl" in data_source or data_source.startswith("pubmed"):
        return (
            "You are a helpful assistant specialized in test-time learning classification. "
            "Based on the provided context and examples, learn the classification patterns and "
            "classify new content according to the established patterns. When providing classification answers, "
            "use the format \\boxed{label} where label is a single number representing the classification category."
        )
    elif data_source == "lme_train" or data_source.startswith("longmemeval_s"):
        return (
            "You are a helpful assistant with access to personalized information about the user. "
            "Use the information from the provided context to answer questions in a personalized manner. "
            "Make sure to recall and utilize the user's personal information correctly in your responses."
        )
    else:
        return (
            "You are a helpful assistant. Answer the question as accurately as possible based on "
            "the provided context. Be concise and focus on providing the most relevant information."
        )


def compute_score(data_source, predicted_answer, gold_answer, question=None):
    if data_source == "booksum":
        if not isinstance(gold_answer, list):
            gold_answer = gold_answer.split(", ")

        hit = 0
        for keyword in gold_answer:
            if keyword.lower() in predicted_answer.lower():
                hit += 1
        return hit / len(gold_answer) if gold_answer else 0.0

    elif data_source == "pubmed-rct":
        extracted_answer = _extract_answer_from_response(predicted_answer)
        extracted_answer = extracted_answer.strip("\"'").strip()
        single_digit_pattern = r"^\d+$"

        if not re.match(single_digit_pattern, extracted_answer):
            return 0.0

        gold_num = str(gold_answer).strip("\"'").strip()
        return 1.0 if extracted_answer == gold_num else 0.0

    elif data_source == "perltqa":
        gold_str = str(gold_answer)
        if ";" in gold_str:
            parts = gold_str.split(";")
            total_hit = 0
            for answer in parts:
                if answer.lower().strip() in predicted_answer.lower():
                    total_hit += 1
            return total_hit / len(parts) if parts else 0.0
        else:
            return 1.0 if gold_str.lower() in predicted_answer.lower() else 0.0

    elif data_source == "squad" or data_source == "hotpotqa":
        if isinstance(gold_answer, list):
            answer_text = str(gold_answer[0]) if gold_answer else ""
        else:
            answer_text = gold_answer.get("text", gold_answer) if isinstance(gold_answer, dict) else str(gold_answer)
        return 1.0 if answer_text.lower() in predicted_answer.lower() else 0.0

    else:
        return evaluate_wrt_source({"output": predicted_answer}, gold_answer, data_source)


def build_sft_record(call: dict) -> dict:
    return {"messages": call["messages"]}


def qa_key(sample_idx: int, qa_idx: int) -> str:
    return f"{sample_idx}_{qa_idx}"


def _is_stale_result(result: dict) -> bool:
    if result.get("error") or result.get("skipped"):
        return False
    return result.get("input_tokens", -1) == 0 and result.get("output_tokens", -1) == 0


def _parse_qa_key(key: str) -> Tuple[int, int]:
    sample_idx, qa_idx = key.split("_", 1)
    return int(sample_idx), int(qa_idx)


def _load_checkpoint(checkpoint_path: str) -> dict:
    candidates = [p for p in (checkpoint_path, checkpoint_path + ".tmp") if os.path.exists(p)]
    for path in candidates:
        try:
            with open(path, "r") as f:
                data = json.load(f)
            if isinstance(data, dict) and "completed" in data:
                return data
            print(f"WARNING: checkpoint {path} missing 'completed' key; trying next.")
        except (json.JSONDecodeError, ValueError) as e:
            print(f"WARNING: Failed to load checkpoint from {path}: {e}")
    if candidates:
        print("WARNING: all checkpoint candidates unreadable; starting fresh.")
    return {"completed": {}}


def _save_checkpoint(checkpoint_path: str, data: dict):
    tmp_path = checkpoint_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp_path, checkpoint_path)


def _output_path(output_dir: str, name: str, suffix: str = None) -> str:
    if suffix is not None:
        return os.path.join(output_dir, f"tier_sft_{name}_{suffix}.jsonl")
    return os.path.join(output_dir, f"tier_sft_{name}.jsonl")


def _extract_P1_from_completed(val: dict) -> list:
    outputs = val.get("outputs") or {}
    return [outputs["P1"]] if outputs.get("P1") else []


def _extract_R1_from_completed(val: dict) -> list:
    outputs = val.get("outputs") or {}
    return [outputs["R1"]] if outputs.get("R1") else []


def _extract_P1_filtered_from_completed(val: dict) -> list:
    filtered = val.get("outputs", {}).get("P1_filtered")
    return [filtered] if filtered else []


def _extract_R1_filtered_from_completed(val: dict) -> list:
    filtered = val.get("outputs", {}).get("R1_filtered")
    return [filtered] if filtered else []


EXTRACT_FNS = {
    "P1": _extract_P1_from_completed,
    "R1": _extract_R1_from_completed,
    "P1_filtered": _extract_P1_filtered_from_completed,
    "R1_filtered": _extract_R1_filtered_from_completed,
}


def _rebuild_output_files(output_dir: str, completed: dict, name: str, extract_fn, suffix: str = None):
    path = _output_path(output_dir, name, suffix)
    lines = []
    for key in sorted(completed.keys(), key=_parse_qa_key):
        val = completed[key]
        records = extract_fn(val)
        if records:
            lines.extend(json.dumps(r, ensure_ascii=False) for r in records)
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
    return len(lines)


def load_memalpha_qa_pairs(dataset_path: str) -> List[dict]:
    import pandas as pd

    df = pd.read_parquet(dataset_path)
    qa_pairs = []

    for _, row in df.iterrows():
        sample_idx = int(row.instance_id)
        data_source = row.get("data_source", "")
        qas = row.questions_and_answers
        if isinstance(qas, str):
            qas = json.loads(qas)

        qa_list = qas["train"] if isinstance(qas, dict) and "train" in qas else qas
        if not isinstance(qa_list, list):
            raise ValueError(f"Unexpected QA format for sample {sample_idx}: {type(qa_list)}")

        for qa_idx, qa in enumerate(qa_list):
            question = qa.get("question", "")
            answer = qa.get("answer", "")
            if question:
                qa_pairs.append(
                    {
                        "sample_idx": sample_idx,
                        "qa_idx": qa_idx,
                        "question": question,
                        "answer": answer,
                        "data_source": data_source,
                    }
                )

    return qa_pairs


class SimpleAnswerGenerator:
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def generate_answer(
        self,
        question: str,
        contexts: List,
        system_prompt: str,
        allow_no_context: bool = False,
    ) -> str:
        if not contexts and not allow_no_context:
            return ""

        from models.memory_entry import MemoryEntry

        context_str = ""
        if contexts:
            formatted = []
            for i, entry in enumerate(contexts, 1):
                if isinstance(entry, MemoryEntry):
                    parts = [f"[Info {i}] {entry.lossless_restatement}"]
                    if entry.timestamp:
                        parts.append(f"Time: {entry.timestamp}")
                    formatted.append(" | ".join(parts))
                else:
                    formatted.append(f"[Info {i}] {entry}")
            context_str = "\n".join(formatted)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: {question}\n\nContext:\n{context_str}"},
        ]

        response, _ = self.llm_client.chat_completion(messages, temperature=0.2, response_format=None)
        return response


class TierSFTDataGenerator:
    def __init__(
        self,
        config_mod,
        dataset_path: str,
        base_lancedb_path: str,
        output_dir: str,
        base_urls: List[str],
        max_workers: int = 16,
        num_qa: int = None,
        sample_stride: int = None,
        sample_offset: int = None,
        force_escalate: bool = False,
    ):
        self.config = config_mod
        self.dataset_path = dataset_path
        self.base_lancedb_path = base_lancedb_path
        self.output_dir = output_dir
        self.base_urls = base_urls
        self.max_workers = max_workers
        self.num_qa = num_qa
        self.sample_stride = sample_stride
        self.sample_offset = sample_offset
        self.force_escalate = force_escalate

        os.makedirs(output_dir, exist_ok=True)

        self._fps = {}

    @property
    def _shard_suffix(self) -> str:
        if self.sample_offset is not None:
            return f"shard_{self.sample_offset}"
        return "main"

    def _get_sample_db_path(self, sample_idx: int) -> str:
        return os.path.join(self.base_lancedb_path, f"sample_{sample_idx}")

    def _open_output_files(self, truncate: bool = False):
        suffix = self._shard_suffix
        for name in OUTPUT_NAMES + FILTERED_NAMES:
            path = _output_path(self.output_dir, name, suffix)
            mode = "w" if truncate else "a"
            self._fps[name] = open(path, mode, encoding="utf-8")

    def _close_output_files(self):
        for name, fp in self._fps.items():
            if fp:
                fp.close()
        self._fps.clear()

    def _append_jsonl(self, name: str, record: dict):
        fp = self._fps.get(name)
        if fp:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
            fp.flush()

    def _process_single_qa(
        self,
        retriever: RecordingTierRetriever,
        answer_generator: SimpleAnswerGenerator,
        real_client: LLMClient,
        sample_idx: int,
        qa_idx: int,
        question: str,
        data_source: str = "",
        gold_answer: str = "",
        force_escalate: bool = False,
    ):
        tier_names = ["TIER1", "TIER2", "TIER3", "TIER4"]
        tier_scores: Dict[str, Optional[Dict[str, Any]]] = {name: None for name in tier_names}

        original_judge = retriever._retriever._judge_minimal

        def _patched_judge(query, results):
            tier_name = getattr(retriever._retriever, "_active_tier", None)
            if tier_name is None:
                tier_idx = len([v for v in tier_scores.values() if v is not None])
                tier_name = tier_names[tier_idx] if tier_idx < len(tier_names) else None
            if tier_name and tier_scores.get(tier_name) is None:
                tier_ans = ""
                tier_score = 0.0
                if results:
                    try:
                        tier_ans = answer_generator.generate_answer(
                            question,
                            list(results),
                            system_prompt=_get_system_prompt_for_data_source(data_source),
                            allow_no_context=False,
                        )
                        if gold_answer and tier_ans:
                            tier_score = compute_score(data_source, tier_ans, gold_answer, question)
                    except Exception as e:
                        tqdm.write(f"  [TierScore {tier_name}] answer gen failed: {e}")

                tier_scores[tier_name] = {
                    "pred_answer": tier_ans,
                    "score": round(tier_score, 4),
                    "context_count": len(results),
                }

            return False if force_escalate else original_judge(query, results)

        retriever._retriever._judge_minimal = _patched_judge

        try:
            contexts = retriever.retrieve(question)

            classified: Dict[str, list] = {
                "P1": [],
                "R1": [],
                "unknown": [],
            }
            for call in retriever.calls:
                category = classify_call(call)
                if category in ("P1", "R1"):
                    classified[category].append(call)

            qa_retrieval_input = retriever._input_tokens
            qa_retrieval_output = retriever._output_tokens

            final_tier = retriever.last_tier
        finally:
            retriever._retriever._judge_minimal = original_judge

        a1_input = 0
        a1_output = 0
        answer = ""
        final_score = 0.0
        system_prompt = _get_system_prompt_for_data_source(data_source)

        allow_no_context = retriever.last_status == "fallback"

        a1_recording = RecordingLLMClient(real_client)
        saved_a1_llm = answer_generator.llm_client
        answer_generator.llm_client = a1_recording
        try:
            answer = answer_generator.generate_answer(
                question,
                contexts,
                system_prompt=system_prompt,
                allow_no_context=allow_no_context,
            )

            a1_input = a1_recording.input_tokens
            a1_output = a1_recording.output_tokens

            if gold_answer and answer:
                try:
                    final_score = compute_score(data_source, answer, gold_answer, question)
                except Exception:
                    final_score = 0.0
        finally:
            answer_generator.llm_client = saved_a1_llm

        P1_recs = [build_sft_record(c) for c in classified.get("P1", [])]
        R1_recs = [build_sft_record(c) for c in classified.get("R1", [])]

        t2_score = tier_scores.get("TIER2", {}).get("score") if tier_scores.get("TIER2") else None
        t3_score = tier_scores.get("TIER3", {}).get("score") if tier_scores.get("TIER3") else None
        t4_score = tier_scores.get("TIER4", {}).get("score") if tier_scores.get("TIER4") else None

        P1_out = None
        P1_filtered = None
        if P1_recs:
            p1_reason = "TIER3 not called" if t3_score is None else "TIER3 score decreased"
            p1_base = {
                "sample_idx": sample_idx,
                "qa_idx": qa_idx,
                "data_source": data_source,
                "question": question,
                "final_tier": final_tier,
                "messages": P1_recs[0]["messages"],
                "pred_answer": answer,
                "gt_answer": gold_answer,
                "final_score": round(final_score, 4),
                "tier_scores": tier_scores,
            }
            if t3_score is not None and (t2_score is None or t3_score >= t2_score):
                P1_out = p1_base
            else:
                P1_filtered = {**p1_base, "filtered_reason": p1_reason}

        R1_out = None
        R1_filtered = None
        if R1_recs:
            r1_reason = "TIER4 not called" if t4_score is None else "TIER4 score decreased"
            r1_base = {
                "sample_idx": sample_idx,
                "qa_idx": qa_idx,
                "data_source": data_source,
                "question": question,
                "final_tier": final_tier,
                "rounds": R1_recs,
                "pred_answer": answer,
                "gt_answer": gold_answer,
                "final_score": round(final_score, 4),
                "tier_scores": tier_scores,
            }
            if t4_score is None:
                R1_out = r1_base
            elif t3_score is None or t4_score >= t3_score:
                R1_out = r1_base
            else:
                R1_filtered = {**r1_base, "filtered_reason": r1_reason}

        return {
            "P1": P1_out,
            "P1_filtered": P1_filtered,
            "R1": R1_out,
            "R1_filtered": R1_filtered,
            "final_tier": final_tier,
            "input_tokens": qa_retrieval_input + a1_input,
            "output_tokens": qa_retrieval_output + a1_output,
            "call_count": len(retriever.calls) + len(a1_recording.calls),
            "classified": {k: len(v) for k, v in classified.items()},
            "final_score": round(final_score, 4),
            "tier_scores": tier_scores,
            "p1_kept": P1_out is not None,
            "p1_filtered_reason": None
            if P1_out
            else ("TIER3 not called" if t3_score is None else "TIER3 score decreased"),
            "r1_kept": R1_out is not None,
            "r1_filtered_reason": None
            if R1_out
            else ("TIER4 not called" if t4_score is None else "TIER4 score decreased"),
        }

    def _process_sample(
        self,
        sample_idx: int,
        sample_entries: list,
        url: str,
        checkpoint: dict,
        lock: threading.Lock,
        bar: tqdm,
        checkpoint_path: str,
    ):
        sample_db_path = self._get_sample_db_path(sample_idx)
        if not os.path.exists(sample_db_path):
            with lock:
                pending_keys = []
                for e in sample_entries:
                    key = qa_key(sample_idx, e["qa_idx"])
                    if key in checkpoint["completed"] and not _is_stale_result(checkpoint["completed"][key]):
                        continue
                    checkpoint["completed"][key] = {"skipped": True, "reason": "no_db"}
                    pending_keys.append(key)
                if pending_keys:
                    _save_checkpoint(checkpoint_path, checkpoint)
                    for _ in pending_keys:
                        bar.update(1)
            return

        real_client = LLMClient(config=self.config, base_url=url)
        embedding_model = EmbeddingModel(config=self.config)
        vector_store = VectorStore(
            config=self.config,
            db_path=sample_db_path,
            embedding_model=embedding_model,
        )

        tier_retriever = TierRetriever(
            config=self.config,
            llm_client=real_client,
            vector_store=vector_store,
            judge_llm_client=real_client,
            enable_parallel_retrieval=True,
        )

        recording_retriever = RecordingTierRetriever(tier_retriever)
        answer_generator = SimpleAnswerGenerator(real_client)

        save_counter = 0
        try:
            for e in sample_entries:
                qa_idx = e["qa_idx"]
                question = e["question"]
                data_source = e.get("data_source", "")
                key = qa_key(sample_idx, qa_idx)
                # Skip: "icl" in data_source or data_source.startswith("pubmed")
                if "icl" in data_source or data_source.startswith("pubmed"):
                    with lock:
                        checkpoint["completed"][key] = {
                            "sample_idx": sample_idx,
                            "qa_idx": qa_idx,
                            "data_source": data_source,
                            "skipped": True,
                            "skip_reason": "icl/pubmed source excluded",
                        }
                        save_counter += 1
                        if save_counter >= CHECKPOINT_SAVE_INTERVAL:
                            _save_checkpoint(checkpoint_path, checkpoint)
                            save_counter = 0
                        bar.update(1)
                    tqdm.write(f"\n[Sample {sample_idx} Q{qa_idx}] SKIP data_source={data_source}")
                    continue
                gold_answer = e.get("answer", "")

                with lock:
                    existing = checkpoint["completed"].get(key)
                    if existing and not _is_stale_result(existing):
                        continue

                tqdm.write(f"\n[Sample {sample_idx} Q{qa_idx}] {question[:100]}")

                try:
                    result = self._process_single_qa(
                        retriever=recording_retriever,
                        answer_generator=answer_generator,
                        real_client=real_client,
                        sample_idx=sample_idx,
                        qa_idx=qa_idx,
                        question=question,
                        data_source=data_source,
                        gold_answer=gold_answer,
                        force_escalate=self.force_escalate,
                    )

                    P1_out = result["P1"]
                    P1_filtered = result["P1_filtered"]
                    R1_out = result["R1"]
                    R1_filtered = result["R1_filtered"]
                    qa_input = result["input_tokens"]
                    qa_output = result["output_tokens"]

                    with lock:
                        if P1_out:
                            self._append_jsonl("P1", P1_out)
                        elif P1_filtered:
                            self._append_jsonl("P1_filtered", P1_filtered)
                        if R1_out:
                            self._append_jsonl("R1", R1_out)
                        elif R1_filtered:
                            self._append_jsonl("R1_filtered", R1_filtered)

                        checkpoint["completed"][key] = {
                            "sample_idx": sample_idx,
                            "qa_idx": qa_idx,
                            "data_source": data_source,
                            "final_tier": result["final_tier"],
                            "final_score": result.get("final_score", 0.0),
                            "input_tokens": qa_input,
                            "output_tokens": qa_output,
                            "outputs": {
                                "P1": P1_out,
                                "R1": R1_out,
                                "P1_filtered": result.get("P1_filtered"),
                                "R1_filtered": result.get("R1_filtered"),
                            },
                            "tier_scores": result.get("tier_scores", {}),
                            "p1_kept": result.get("p1_kept", False),
                            "p1_filtered_reason": result.get("p1_filtered_reason"),
                            "r1_kept": result.get("r1_kept", False),
                            "r1_filtered_reason": result.get("r1_filtered_reason"),
                        }
                        save_counter += 1
                        if save_counter >= CHECKPOINT_SAVE_INTERVAL:
                            _save_checkpoint(checkpoint_path, checkpoint)
                            save_counter = 0
                        bar.update(1)

                    tier_scores_str = ""
                    ts = result.get("tier_scores", {})
                    score_parts = []
                    for t in ["TIER1", "TIER2", "TIER3", "TIER4"]:
                        if ts.get(t):
                            score_parts.append(f"{t}={ts[t]['score']:.2f}")
                    if score_parts:
                        tier_scores_str = f" scores=[{' '.join(score_parts)}]"

                    p1_info = f" P1={'kept' if result.get('p1_kept') else 'drop(' + str(result.get('p1_filtered_reason')) + ')'}"
                    r1_info = f" R1={'kept' if result.get('r1_kept') else 'drop(' + str(result.get('r1_filtered_reason')) + ')'}"

                    tqdm.write(
                        f"  tier={result['final_tier']} "
                        f"calls={result['call_count']} "
                        f"score={result.get('final_score', 0):.3f}"
                        f"{tier_scores_str}"
                        f"{p1_info}"
                        f"{r1_info}"
                    )
                except Exception as exc:
                    tqdm.write(f"ERROR Sample {sample_idx} Q{qa_idx}: {exc}")
                    with lock:
                        checkpoint["completed"][key] = {
                            "sample_idx": sample_idx,
                            "qa_idx": qa_idx,
                            "error": str(exc),
                            "input_tokens": 0,
                            "output_tokens": 0,
                        }
                        _save_checkpoint(checkpoint_path, checkpoint)
                        bar.update(1)
        finally:
            del recording_retriever
            del tier_retriever
            del vector_store
            del real_client

    def _load_entries(self):
        qa_pairs = load_memalpha_qa_pairs(self.dataset_path)
        if self.num_qa:
            qa_pairs = qa_pairs[: self.num_qa]
        return qa_pairs

    def _restore_checkpoint_and_outputs(self, checkpoint: dict, resume: bool):
        completed = checkpoint.get("completed", {})
        if not resume or not completed:
            return

        for name in OUTPUT_NAMES + FILTERED_NAMES:
            extract_fn = EXTRACT_FNS.get(name)
            if extract_fn is None:
                continue
            count = _rebuild_output_files(self.output_dir, completed, name, extract_fn, self._shard_suffix)
            if count > 0:
                print(f"  Rebuilt tier_sft_{name}_{self._shard_suffix}.jsonl: {count} lines")

    def generate(self, resume: bool = True):
        base_ckpt_name = (
            f"checkpoint_{self.sample_offset}.json" if self.sample_offset is not None else "checkpoint.json"
        )
        checkpoint_path = os.path.join(self.output_dir, base_ckpt_name)
        checkpoint = _load_checkpoint(checkpoint_path) if resume else {"completed": {}}

        entries = self._load_entries()

        if self.sample_stride is not None and self.sample_offset is not None:
            unique_samples = sorted(set(e["sample_idx"] for e in entries))
            kept_samples = set(s for s in unique_samples if (s - self.sample_offset) % self.sample_stride == 0)
            entries = [e for e in entries if e["sample_idx"] in kept_samples]

        self._restore_checkpoint_and_outputs(checkpoint, resume)

        total = len(entries)
        completed_keys = set(checkpoint["completed"].keys())
        already_done = sum(1 for e in entries if qa_key(e["sample_idx"], e["qa_idx"]) in completed_keys)
        num_stale = sum(
            1
            for e in entries
            if _is_stale_result(checkpoint["completed"].get(qa_key(e["sample_idx"], e["qa_idx"]), {}))
        )
        remaining = total - already_done + num_stale

        pct = (already_done - num_stale) * 100 // total if total else 0

        print(f"\n{'=' * 80}")
        print(" Tier SFT Data Generation (Plan + GapPlan)".center(80))
        print(f"{'=' * 80}")
        print(f"  Total entries: {total}")
        print(f"  Resume: {already_done - num_stale} done ({pct}%), {remaining} remaining")
        if num_stale:
            print(f"  Stale (re-do): {num_stale} QA(s) with 0 tokens")
        print(f"  URLs: {len(self.base_urls)}, max workers: {self.max_workers}")
        print(f"  Output dir: {self.output_dir}")
        print(f"  LanceDB path: {self.base_lancedb_path}")
        print(f"{'=' * 80}\n")

        if remaining == 0:
            print("All entries already completed.")
            self._write_stats(checkpoint)
            return

        bar = tqdm(
            total=total,
            initial=already_done - num_stale,
            unit="qa",
            dynamic_ncols=True,
            file=sys.stderr,
        )
        lock = threading.Lock()

        existing_outputs = [
            _output_path(self.output_dir, name, self._shard_suffix)
            for name in OUTPUT_NAMES + FILTERED_NAMES
            if os.path.exists(_output_path(self.output_dir, name, self._shard_suffix))
        ]
        truncate = (not resume) and bool(existing_outputs)
        if truncate and not resume:
            print("Fresh run: truncating existing output files.")
        elif truncate and resume and existing_outputs:
            print(
                f"WARNING: {len(existing_outputs)} output file(s) already exist but "
                f"resume was requested; truncating them to avoid stale/duplicate "
                f"records. Existing checkpoint preserved."
            )
        self._open_output_files(truncate=truncate)

        pending = [
            e
            for e in entries
            if qa_key(e["sample_idx"], e["qa_idx"]) not in completed_keys
            or _is_stale_result(checkpoint["completed"].get(qa_key(e["sample_idx"], e["qa_idx"]), {}))
        ]

        urls = self.base_urls if self.base_urls else [None]
        n_workers = min(self.max_workers, len(urls))
        tqdm.write(f"Parallel mode: {n_workers} worker(s) / {len(urls)} URL(s)")

        sample_groups: Dict[int, list] = {}
        for e in pending:
            sample_groups.setdefault(e["sample_idx"], []).append(e)

        unique_sample_ids = sorted(sample_groups.keys())
        tqdm.write(f"  Unique samples: {len(unique_sample_ids)}")

        try:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = {}
                for i, (sid, group) in enumerate(sample_groups.items()):
                    futures[
                        pool.submit(
                            self._process_sample,
                            sid,
                            group,
                            urls[i % len(urls)],
                            checkpoint,
                            lock,
                            bar,
                            checkpoint_path,
                        )
                    ] = sid

                for future in as_completed(futures):
                    sid = futures[future]
                    try:
                        future.result()
                    except Exception as exc:
                        tqdm.write(f"ERROR: sample {sid} worker raised {exc}")
        finally:
            self._close_output_files()

        _save_checkpoint(checkpoint_path, checkpoint)
        bar.close()
        self._write_stats(checkpoint)

    def finalize(self):
        import glob as _glob

        pattern = os.path.join(self.output_dir, "checkpoint_*.json")
        ckpt_files = sorted(_glob.glob(pattern))
        if not ckpt_files:
            ckpt_path = os.path.join(self.output_dir, "checkpoint.json")
            if os.path.exists(ckpt_path):
                ckpt_files = [ckpt_path]

        if not ckpt_files:
            print("No checkpoint data found. Nothing to finalize.")
            return

        merged = {"completed": {}}
        for ckpt_path in ckpt_files:
            data = _load_checkpoint(ckpt_path)
            for key, val in data.get("completed", {}).items():
                if key not in merged["completed"]:
                    merged["completed"][key] = val

        print(f"Finalizing from {len(ckpt_files)} checkpoint(s): {len(merged['completed'])} results.")

        for name in OUTPUT_NAMES + FILTERED_NAMES:
            extract_fn = EXTRACT_FNS.get(name)
            if extract_fn is None:
                continue
            count = _rebuild_output_files(self.output_dir, merged["completed"], name, extract_fn)
            print(f"  tier_sft_{name}.jsonl: {count} lines")

        self._write_stats(merged)

    def _write_stats(self, checkpoint: dict):
        completed = checkpoint.get("completed", {})
        if not completed:
            print("No results.")
            return

        tier_counts = Counter()
        total_in = 0
        total_out = 0
        error_count = 0
        skipped_count = 0
        scores = []

        p1_total = p1_kept = p1_filtered_tier3_not_called = p1_filtered_score_decreased = 0
        r1_total = r1_kept = r1_filtered_tier4_not_called = r1_filtered_score_decreased = 0

        tier_score_changes = {
            "TIER1_to_TIER2": {"improved": 0, "decreased": 0, "same": 0, "total": 0},
            "TIER2_to_TIER3": {"improved": 0, "decreased": 0, "same": 0, "total": 0},
            "TIER3_to_TIER4": {"improved": 0, "decreased": 0, "same": 0, "total": 0},
        }

        for v in completed.values():
            if v.get("skipped"):
                skipped_count += 1
                continue
            if v.get("error"):
                error_count += 1
                continue
            tier_counts[v.get("final_tier", "UNKNOWN")] += 1
            total_in += v.get("input_tokens", 0)
            total_out += v.get("output_tokens", 0)
            s = v.get("final_score")
            if s is not None:
                scores.append(s)

            outputs = v.get("outputs") or {}
            tier_scores = v.get("tier_scores", {})

            if outputs.get("P1"):
                p1_total += 1
                p1_kept += 1
            elif outputs.get("P1_filtered"):
                p1_total += 1
                reason = outputs["P1_filtered"].get("filtered_reason") or v.get("p1_filtered_reason")
                if reason == "TIER3 not called":
                    p1_filtered_tier3_not_called += 1
                elif reason == "TIER3 score decreased":
                    p1_filtered_score_decreased += 1
                else:
                    p1_filtered_tier3_not_called += 1

            if outputs.get("R1"):
                r1_total += 1
                r1_kept += 1
            elif outputs.get("R1_filtered"):
                r1_total += 1
                reason = outputs["R1_filtered"].get("filtered_reason") or v.get("r1_filtered_reason")
                if reason == "TIER4 not called":
                    r1_filtered_tier4_not_called += 1
                elif reason == "TIER4 score decreased":
                    r1_filtered_score_decreased += 1
                else:
                    r1_filtered_tier4_not_called += 1

            # t1_score = tier_scores.get("TIER1", {}).get("score")
            # t2_score = tier_scores.get("TIER2", {}).get("score")
            # t3_score = tier_scores.get("TIER3", {}).get("score")
            # t4_score = tier_scores.get("TIER4", {}).get("score")
            # Read tier scores safely, including None values.
            def safe_get_score(ts_dict, tier_name):
                val = ts_dict.get(tier_name)
                if isinstance(val, dict):
                    return val.get("score")
                return None

            t1_score = safe_get_score(tier_scores, "TIER1")
            t2_score = safe_get_score(tier_scores, "TIER2")
            t3_score = safe_get_score(tier_scores, "TIER3")
            t4_score = safe_get_score(tier_scores, "TIER4")

            if t1_score is not None and t2_score is not None:
                tier_score_changes["TIER1_to_TIER2"]["total"] += 1
                if t2_score > t1_score:
                    tier_score_changes["TIER1_to_TIER2"]["improved"] += 1
                elif t2_score < t1_score:
                    tier_score_changes["TIER1_to_TIER2"]["decreased"] += 1
                else:
                    tier_score_changes["TIER1_to_TIER2"]["same"] += 1

            if t2_score is not None and t3_score is not None:
                tier_score_changes["TIER2_to_TIER3"]["total"] += 1
                if t3_score > t2_score:
                    tier_score_changes["TIER2_to_TIER3"]["improved"] += 1
                elif t3_score < t2_score:
                    tier_score_changes["TIER2_to_TIER3"]["decreased"] += 1
                else:
                    tier_score_changes["TIER2_to_TIER3"]["same"] += 1

            if t3_score is not None and t4_score is not None:
                tier_score_changes["TIER3_to_TIER4"]["total"] += 1
                if t4_score > t3_score:
                    tier_score_changes["TIER3_to_TIER4"]["improved"] += 1
                elif t4_score < t3_score:
                    tier_score_changes["TIER3_to_TIER4"]["decreased"] += 1
                else:
                    tier_score_changes["TIER3_to_TIER4"]["same"] += 1

        if scores:
            import statistics

            avg_score = statistics.mean(scores)
            median_score = statistics.median(scores)
        else:
            avg_score = 0.0
            median_score = 0.0

        stats = {
            "total_completed": len(completed),
            "errors": error_count,
            "skipped": skipped_count,
            "valid": len(completed) - error_count - skipped_count,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "tier_distribution": dict(tier_counts),
            "avg_score": round(avg_score, 4),
            "median_score": round(median_score, 4),
            "scored_count": len(scores),
            "p1_stats": {
                "total": p1_total,
                "kept": p1_kept,
                "filtered_tier3_not_called": p1_filtered_tier3_not_called,
                "filtered_score_decreased": p1_filtered_score_decreased,
            },
            "r1_stats": {
                "total": r1_total,
                "kept": r1_kept,
                "filtered_tier4_not_called": r1_filtered_tier4_not_called,
                "filtered_score_decreased": r1_filtered_score_decreased,
            },
            "tier_score_changes": tier_score_changes,
        }

        stats_path = os.path.join(self.output_dir, "stats.json")
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        print(f"\n{'=' * 80}")
        print(" Tier SFT Data Summary".center(80))
        print(f"{'=' * 80}")
        print(f"  Total: {len(completed)}")
        print(f"  Errors: {error_count}, Skipped: {skipped_count}")
        print(f"  Avg score: {avg_score:.4f} (median: {median_score:.4f}, n={len(scores)})")
        print(f"  Tokens: {total_in / 1e6:.2f}M in / {total_out / 1e6:.2f}M out")

        tier_order = ["TIER1", "TIER2", "TIER3", "TIER4", "FALLBACK"]
        for tier in tier_order:
            c = tier_counts.get(tier, 0)
            if c > 0:
                pct = f"{c / len(completed) * 100:.1f}%" if completed else "0%"
                print(f"  {tier:10s}: {c:5d} ({pct})")

        print(f"\n  P1 records: {p1_total} total, {p1_kept} kept")
        print(f"    - filtered (TIER3 not called): {p1_filtered_tier3_not_called}")
        print(f"    - filtered (score decreased): {p1_filtered_score_decreased}")

        print(f"\n  R1 records: {r1_total} total, {r1_kept} kept")
        print(f"    - filtered (TIER4 not called): {r1_filtered_tier4_not_called}")
        print(f"    - filtered (score decreased): {r1_filtered_score_decreased}")

        print("\n  Tier score changes:")
        for change_key, change_stats in tier_score_changes.items():
            total = change_stats["total"]
            if total > 0:
                improved_pct = change_stats["improved"] / total * 100
                decreased_pct = change_stats["decreased"] / total * 100
                same_pct = change_stats["same"] / total * 100
                print(f"    {change_key}: {total} samples")
                print(f"      improved: {change_stats['improved']} ({improved_pct:.1f}%)")
                print(f"      decreased: {change_stats['decreased']} ({decreased_pct:.1f}%)")
                print(f"      same: {change_stats['same']} ({same_pct:.1f}%)")

        for name in OUTPUT_NAMES + FILTERED_NAMES:
            path = _output_path(self.output_dir, name)
            if os.path.exists(path):
                with open(path) as f:
                    count = sum(1 for _ in f)
                print(f"  tier_sft_{name}: {count} lines")

        print(f"  stats.json written to {stats_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate SFT data for Plan and GapPlan using TierRetrieverV8")
    parser.add_argument(
        "--lancedb-path",
        type=str,
        default="lancedb_data/build/memalpha_qwen3p5_4b_grpo_200step",
        help="Base LanceDB path with per-sample subdirectories",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="datasets/Memalpha/train.parquet",
        help="Path to MemAlpha train.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="sft_data/tier_v8_plan",
    )
    parser.add_argument(
        "--base-urls",
        type=str,
        nargs="+",
        default=["http://localhost:8000/v1"],
    )
    parser.add_argument("--max-workers", type=int, default=16)
    parser.add_argument("--num-qa", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--sample-stride", type=int, default=None)
    parser.add_argument("--sample-offset", type=int, default=None)
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Skip generation; merge shard checkpoints and rebuild output files",
    )
    parser.add_argument(
        "--force-escalate",
        action="store_true",
        help="Force every question to descend through Tier1->4 (judge returns False) "
        "so Plan (Tier3) and GapPlan (Tier4) SFT data are generated for all questions; "
        "the tier-score quality filter is still applied.",
    )

    args = parser.parse_args()

    if args.base_urls:
        config.OPENAI_BASE_URL = args.base_urls[0]
        config.RETRIEVAL_BASE_URL = args.base_urls[0]

    config.LANCEDB_PATH = args.lancedb_path

    generator = TierSFTDataGenerator(
        config_mod=config,
        dataset_path=args.dataset_path,
        base_lancedb_path=args.lancedb_path,
        output_dir=args.output_dir,
        base_urls=args.base_urls,
        max_workers=args.max_workers,
        num_qa=args.num_qa,
        sample_stride=args.sample_stride,
        sample_offset=args.sample_offset,
        force_escalate=args.force_escalate,
    )

    if args.finalize_only:
        generator.finalize()
    else:
        generator.generate(resume=not args.no_resume)


if __name__ == "__main__":
    main()
