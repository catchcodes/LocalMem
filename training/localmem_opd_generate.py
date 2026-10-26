"""
Combined MemoryBuilder + TierRetriever(v8) on-policy rollout, with Multi-Teacher
On-Policy Distillation (OPD) support.

One rollout = :
  1. MemoryBuilder chunk extraction (on-policy, student model) -> writes memory
     entries into a per-sample LanceDB table.
  2. For every question in ``metadata.qa_list``, run the 4-Tier + FALLBACK
     escalation ladder from ``core/tier_retriever.py``:
       Tier 1: semantic(k=15)              -> Judge (external, fixed LLM)
       Tier 2: semantic(k=25)              -> Judge (external, fixed LLM)
       Tier 3: Plan (on-policy, student)   -> 3-layer retrieval -> Judge (external)
       Tier 4: Gap-Plan (on-policy, student) -> 3-layer retrieval -> Judge (external)
       FALLBACK: return accumulated context
     Followed by AnswerGenerator.generate_answer (external, fixed LLM).
  3. Reward = mean F1(pred_answer, gold_answer) over qa_list, uniformly
     distributed (via GRPO group-norm, same mechanism as
     ``training/localmem_generate.py``) across every *trainable* chunk:
     builder-extraction chunks + Tier-3 Plan chunks + Tier-4 Gap-Plan chunks.

Multi-Teacher OPD:
  Each trainable chunk is tagged with a ``chunk_role`` ("builder" / "plan" /
  "gap_plan"). ``reward_func`` additionally queries the matching *teacher*
  sglang server (MemoryBuilder-GRPO teacher for "builder" chunks,
  MemoryRetriever-SFT teacher for "plan"/"gap_plan" chunks) to obtain
  token-level teacher log-probs, and stores them on
  ``sample.teacher_log_probs`` (list aligned with ``valid_chunk_indices``),
  which slime's OPD KL penalty (``--use-opd --opd-type sglang``) consumes on
  top of the GRPO advantage computed from the real F1 reward.
"""

import asyncio
import concurrent.futures
import contextvars
import functools
import json
import os
import time
from typing import Any, Dict, List

import aiohttp
import torch
from slime.rollout.sglang_rollout import GenerateState
from slime.utils.http_utils import post
from slime.utils.types import Sample

import config as localmem_config
from core.prompts import GAP_PLAN_PROMPT, PLAN_ONLY_PROMPT
from core.tier_retriever import TierRetriever
from training.eval_utils import compute_score
from training.localmem import LocalMemSystem
from training.localmem_generate import format_conversation, get_qa_system_prompt
from training.localmem_utils import JSONParseError, extract_json, parse_llm_response

# ============================================================================
# Dedicated thread pool for blocking external calls (Judge LLM, layer
# retrieval, semantic search). The default asyncio executor only has
# min(32, cpu_count()+4) workers shared by the WHOLE process; with
# rollout-batch-size * n-samples-per-prompt concurrent samples, each issuing
# many blocking calls per question, that default pool becomes a severe
# throughput bottleneck (calls queue up instead of running concurrently).
# ============================================================================

_EXTERNAL_CALL_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=int(os.environ.get("OPD_EXTERNAL_CALL_WORKERS", "128")),
    thread_name_prefix="opd-external-call",
)


def _to_thread(fn, *args, **kwargs):
    """Like asyncio.to_thread, but uses a dedicated large thread pool instead
    of the default (small, process-wide-shared) executor."""
    loop = asyncio.get_running_loop()
    return loop.run_in_executor(_EXTERNAL_CALL_EXECUTOR, functools.partial(fn, *args, **kwargs))


async def _gather_or_cancel(*coroutines):
    tasks = [asyncio.create_task(coroutine) for coroutine in coroutines]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _cleanup_memory_system(vector_store, embedding_model) -> None:
    try:
        vector_store.drop_table()
    finally:
        close_embedding = getattr(embedding_model, "close", None)
        if close_embedding is not None:
            close_embedding()


_memory_cleanup_callbacks = contextvars.ContextVar("memory_cleanup_callbacks", default=None)


def _register_memory_cleanup(vector_store, embedding_model) -> None:
    callbacks = _memory_cleanup_callbacks.get()
    if callbacks is None:
        raise RuntimeError("Memory cleanup was registered outside a rollout scope")
    callbacks.append(functools.partial(_cleanup_memory_system, vector_store, embedding_model))


def _with_memory_cleanup(func):
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        callbacks = []
        token = _memory_cleanup_callbacks.set(callbacks)
        try:
            return await func(*args, **kwargs)
        finally:
            try:
                for callback in reversed(callbacks):
                    await _to_thread(callback)
            finally:
                _memory_cleanup_callbacks.reset(token)

    return wrapper


# NOTE: deliberately NOT reusing a shared aiohttp.ClientSession across calls
# here. A shared session created lazily on first use binds to whatever event
# loop is running at that moment; if the rollout engine ever tears down and
# recreates its event loop, every subsequent request on a cached session can
# fail. Each request now raises loudly so the rollout cannot silently train
# with an invalid zero-KL teacher signal. This mirrors the
# upstream ``slime.rollout.on_policy_distillation.reward_func`` behavior,
# which also opens a fresh session per call for the same reason. The extra
# per-call TCP handshake cost is small relative to the teacher forward pass.


# ============================================================================
# Chunk roles
# ============================================================================

CHUNK_ROLE_BUILDER = "builder"
CHUNK_ROLE_PLAN = "plan"
CHUNK_ROLE_GAP_PLAN = "gap_plan"

# Reward multiplier applied to a builder chunk that hit finish_reason=="length"
# (got cut off) but still parsed >=1 memory entry before the cutoff. Tunable
# via env var without touching the reward logic.
BUILDER_TRUNCATION_DISCOUNT = float(os.environ.get("OPD_BUILDER_TRUNCATION_DISCOUNT", "0.8"))

BUILDER_SYSTEM_PROMPT = (
    "You are a professional information extraction assistant, "
    "skilled at extracting structured, unambiguous information from conversations. "
    "You must output valid JSON format."
)
PLAN_SYSTEM_PROMPT = "You are an intelligent retrieval planner. You must output valid JSON format."
GAP_PLAN_SYSTEM_PROMPT = "You are a retrieval gap planner. You must output valid JSON format."

# ============================================================================
# Multi-Teacher OPD: teacher sglang server URLs (chunk_role -> generate URL)
# ============================================================================

BUILDER_TEACHER_URL = os.environ.get("OPD_BUILDER_TEACHER_URL", "http://127.0.0.1:13141/generate")
RETRIEVER_TEACHER_URL = os.environ.get("OPD_RETRIEVER_TEACHER_URL", "http://127.0.0.1:13142/generate")


_KNOWN_CHUNK_ROLES = (CHUNK_ROLE_BUILDER, CHUNK_ROLE_PLAN, CHUNK_ROLE_GAP_PLAN)


def _teacher_url_for_role(role: str) -> str:
    if role == CHUNK_ROLE_BUILDER:
        return BUILDER_TEACHER_URL
    if role not in _KNOWN_CHUNK_ROLES:
        print(
            f"[OPD] WARNING: unrecognized chunk_role={role!r}, "
            f"defaulting to retriever teacher. This may indicate a bug."
        )
    # plan / gap_plan -> retriever teacher
    return RETRIEVER_TEACHER_URL


async def _fetch_teacher_log_probs(url: str, token_ids: List[int], response_length: int) -> torch.Tensor:
    """Query a teacher sglang server for token-level log-probs of ``token_ids``
    (prompt + response), then trim to the last ``response_length`` tokens.

    Mirrors ``slime.rollout.on_policy_distillation.reward_func``.
    """
    if response_length <= 0:
        return torch.zeros((0,), dtype=torch.float32)
    if response_length > len(token_ids):
        raise ValueError(
            f"Teacher response length {response_length} exceeds token sequence length {len(token_ids)}"
        )

    payload = {
        "input_ids": token_ids,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": 0,
            "skip_special_tokens": False,
        },
        "return_logprob": True,
        "logprob_start_len": 0,
        "chat_template_kwargs": {
            "enable_thinking": False,
        },
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": False},
            "separate_reasoning": False,
            "enable_thinking": False,
        },
        "require_reasoning": False,
        "enable_thinking": False,
    }
    try:
        timeout = aiohttp.ClientTimeout(total=float(os.environ.get("OPD_TEACHER_TIMEOUT_SECONDS", "600")))
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, json=payload) as resp:
                resp.raise_for_status()
                data = await resp.json()
        raw_logprobs = data["meta_info"]["input_token_logprobs"]
        if not isinstance(raw_logprobs, list) or len(raw_logprobs) < response_length + 1:
            raise ValueError(
                f"Teacher returned {len(raw_logprobs) if isinstance(raw_logprobs, list) else 'invalid'} "
                f"log-prob entries, expected at least {response_length + 1}"
            )
        logprobs = [item[0] for item in raw_logprobs[1:]]
        t = torch.tensor(logprobs, dtype=torch.float32)
        return t[-response_length:]
    except Exception as e:
        raise RuntimeError(f"Teacher log-prob request to {url} failed: {e}") from e


def _fallback_plan(query: str) -> Dict[str, Any]:
    return {
        "required_info": [query],
        "keywords": TierRetriever._extract_word_keywords(query) or [query],
        "persons": [],
        "locations": [],
        "time_expression": None,
        "entities": [],
    }


# ============================================================================
# Generate
# ============================================================================


@_with_memory_cleanup
async def generate(args, sample: Sample, sampling_params) -> Sample:
    assert not args.partial_rollout

    state = GenerateState(args)

    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    table_name = f"memory_{sample.index}"

    group_idx = sample.index // args.n_samples_per_prompt
    num_llm_instances = max(1, getattr(localmem_config, "NUM_LLM_INSTANCES", 2))
    llm_base_port = getattr(localmem_config, "LLM_BASE_PORT", 6000)
    llm_port = llm_base_port + (group_idx % num_llm_instances)
    embedding_port = getattr(localmem_config, "EMBEDDING_BASE_PORT", 5000) + (group_idx % num_llm_instances)
    llm_base_url = f"http://localhost:{llm_port}/v1"

    memory_system = LocalMemSystem(
        localmem_config,
        api_key=getattr(localmem_config, "OPENAI_API_KEY", None) or None,
        model=getattr(localmem_config, "STUDENT_MODEL", localmem_config.LLM_MODEL),
        base_url=llm_base_url,
        db_path=getattr(localmem_config, "TRAINING_DB_PATH", "./memory_database"),
        table_name=table_name,
        clear_db=True,
        enable_thinking=None,
        use_streaming=None,
        enable_planning=None,
        enable_reflection=None,
        max_reflection_rounds=None,
        enable_parallel_retrieval=None,
        max_retrieval_workers=None,
        embedding_api_base_url=f"http://localhost:{embedding_port}/v1",
    )
    _register_memory_cleanup(memory_system.vector_store, memory_system.embedding_model)

    # judge_llm_client / answer_generator both reuse the SAME external, fixed
    # LLM as the current pipeline (memory_system.llm_client). Plan / Gap-Plan
    # are executed on-policy below and therefore do NOT go through
    # tier_retriever.llm_client (kept as None on purpose).
    tier_retriever = TierRetriever(
        config=localmem_config,
        llm_client=None,
        vector_store=memory_system.vector_store,
        judge_llm_client=memory_system.llm_client,
    )

    chunks = sample.prompt if isinstance(sample.prompt, list) else [sample.prompt]

    # ------------------------------------------------------------------
    # Shared on-policy sglang call helper (student model)
    # ------------------------------------------------------------------
    async def sglang_generate_chunk(chunk_idx, system_prompt, user_content):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        prompt_text = format_conversation(messages)
        prompt_token_ids = state.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

        payload = {
            "input_ids": prompt_token_ids,
            "sampling_params": sampling_params,
            "return_logprob": True,
            "chat_template_kwargs": {
                "enable_thinking": False,
            },
            "extra_body": {
                "chat_template_kwargs": {"enable_thinking": False},
                "separate_reasoning": False,
                "enable_thinking": False,
            },
            "require_reasoning": False,
            "enable_thinking": False,
        }

        max_retries = 3
        is_truncated = False
        cur_text = ""
        output = None
        for attempt in range(1, max_retries + 1):
            output = await post(url, payload)
            finish_reason = output["meta_info"]["finish_reason"]["type"]

            if finish_reason == "abort":
                print(f"[WARNING] [{attempt}/{max_retries}] [{sample.index} - {chunk_idx}]: abort")
                if attempt < max_retries:
                    continue
                cur_text = output.get("text", "")
                if not cur_text.strip():
                    return None

            elif finish_reason == "length":
                print(f"[WARNING] [{sample.index} - {chunk_idx}]: length (truncated)")
                is_truncated = True
                cur_text = output.get("text", "")
                if not cur_text.strip():
                    return None

            else:
                cur_text = output["text"]

            break

        if "output_token_logprobs" in output["meta_info"]:
            token_logprobs = output["meta_info"]["output_token_logprobs"]
            cur_token_ids = [x[1] for x in token_logprobs]
            cur_log_probs = [x[0] for x in token_logprobs]
        else:
            cur_token_ids = state.tokenizer(cur_text, add_special_tokens=False)["input_ids"]
            cur_log_probs = [0.0] * len(cur_token_ids)

        chunk_loss_mask = [1] * len(cur_token_ids)
        if is_truncated and cur_token_ids:
            tail_len = min(10, len(cur_token_ids))
            for i in range(len(chunk_loss_mask) - tail_len, len(chunk_loss_mask)):
                chunk_loss_mask[i] = 0

        return {
            "chunk_idx": chunk_idx,
            "tokens": prompt_token_ids + cur_token_ids,
            "response_tokens": cur_token_ids,
            "log_probs": cur_log_probs,
            "loss_mask": chunk_loss_mask,
            "text": cur_text,
            "truncated": is_truncated,
            "input_length": len(prompt_token_ids),
        }

    # ------------------------------------------------------------------
    # Phase 1: MemoryBuilder chunk extraction (on-policy, unchanged logic)
    # ------------------------------------------------------------------
    async def process_builder_chunk(chunk_idx, chunk):
        r = await sglang_generate_chunk(chunk_idx, BUILDER_SYSTEM_PROMPT, chunk)
        if r is None:
            return None

        parse_failed = False
        try:
            # An empty JSON array is also a successful extraction.
            entries = parse_llm_response(r["text"], strict=True)
        except JSONParseError:
            entries = []
            parse_failed = True

        print(r["text"][:200])
        print("......")
        print(r["text"][-200:])
        if parse_failed:
            print(f"[{sample.index} - {chunk_idx}] failed to generate Memory")
        else:
            print(f"[{sample.index} - {chunk_idx}] generated {len(entries)} Memory")

        r["all_entries"] = entries or []
        r["entries"] = [e._to_dict() for e in entries] if entries else []
        r["role"] = CHUNK_ROLE_BUILDER
        r["parse_failed"] = parse_failed
        return r

    chunk_semaphore = asyncio.Semaphore(max(1, int(getattr(args, "localmem_max_chunk_concurrency", 8))))

    async def run_builder_chunk(chunk_idx, chunk):
        async with chunk_semaphore:
            return await process_builder_chunk(chunk_idx, chunk)

    builder_results = await _gather_or_cancel(*[run_builder_chunk(i, chunk) for i, chunk in enumerate(chunks)])
    builder_results = [r for r in builder_results if r is not None]

    all_entries = []
    for r in builder_results:
        all_entries.extend(r["all_entries"])

    if all_entries:
        t0 = time.time()
        await asyncio.to_thread(memory_system.vector_store.add_entries, all_entries)
        print(f"[{sample.index}] Adding {len(all_entries)} Memory cost {time.time() - t0:.2f} s")
    await asyncio.to_thread(memory_system.vector_store.optimize)

    # chunk_idx allocator: continue numbering after builder chunks so that
    # plan / gap_plan chunks never collide with builder chunk indices.
    next_chunk_idx = len(chunks)
    chunk_idx_lock = asyncio.Lock()
    extra_results: List[Dict[str, Any]] = []

    async def alloc_chunk_idx() -> int:
        nonlocal next_chunk_idx
        async with chunk_idx_lock:
            idx = next_chunk_idx
            next_chunk_idx += 1
            return idx

    # ------------------------------------------------------------------
    # Phase 2: per-question 4-Tier + FALLBACK retrieval (TierRetriever v8)
    # Plan / Gap-Plan -> on-policy (student, trainable chunk)
    # Judge / Answer  -> external, fixed LLM (not trained)
    # ------------------------------------------------------------------
    async def judge_minimal_async(query, results):
        return await _to_thread(tier_retriever._judge_minimal, query, results)

    async def run_standard_layer_async(*a, **kw):
        return await _to_thread(tier_retriever._run_standard_layer, *a, **kw)

    async def run_extended_layer_async(*a, **kw):
        return await _to_thread(tier_retriever._run_extended_layer, *a, **kw)

    async def semantic_search_async(query, top_k):
        # LanceDB search is synchronous and can block on embedding and I/O.
        # Keep it on the dedicated executor with the other retrieval calls.
        return await _to_thread(memory_system.vector_store.semantic_search_with_scores, query, top_k)

    async def on_policy_plan(query: str, qa_index: int) -> Dict[str, Any]:
        """Tier-3 planning call - executed on-policy by the student model."""
        chunk_idx = await alloc_chunk_idx()
        prompt = PLAN_ONLY_PROMPT.format(query=query)
        r = await sglang_generate_chunk(chunk_idx, PLAN_SYSTEM_PROMPT, prompt)

        if r is None:
            return _fallback_plan(query)

        parse_failed = False
        try:
            result = extract_json(r["text"])
            if isinstance(result, list):
                if not result:
                    raise ValueError("Empty list from LLM output")
                result = result[0]
            if not isinstance(result, dict):
                raise ValueError(f"Expected dict, got {type(result)}: {result}")

            required_info = result.get("required_info")
            if not isinstance(required_info, list) or not required_info:
                required_info = [query]
            else:
                required_info = TierRetriever._dedupe_preserve_order(required_info) or [query]

            kw = result.get("keywords")
            if not isinstance(kw, list) or not kw:
                kw = TierRetriever._extract_word_keywords(query) or [query]
            else:
                kw = TierRetriever._dedupe_preserve_order(kw) or TierRetriever._extract_word_keywords(query) or [query]

            plan = {
                "required_info": required_info,
                "keywords": kw,
                "persons": result.get("persons") or [],
                "locations": result.get("locations") or [],
                "time_expression": result.get("time_expression"),
                "entities": result.get("entities") or [],
            }
        except Exception as e:
            print(f"[Plan chunk {chunk_idx}] parse failed: {e} - using fallback plan")
            parse_failed = True
            plan = _fallback_plan(query)

        r["role"] = CHUNK_ROLE_PLAN
        r["qa_index"] = qa_index
        r["parse_failed"] = parse_failed
        extra_results.append(r)
        return plan

    async def on_policy_gap_plan(
        query: str,
        required_info: List[str],
        searched_required_info: List[str],
        current_results,
        qa_index: int,
    ) -> List[str]:
        """Tier-4 gap planning call - executed on-policy by the student model."""
        if not required_info:
            return []

        chunk_idx = await alloc_chunk_idx()
        context_str = tier_retriever._format_contexts_for_check(current_results)
        prompt = GAP_PLAN_PROMPT.format(
            query=query,
            required_info=json.dumps(required_info, ensure_ascii=False),
            searched_required_info=json.dumps(searched_required_info, ensure_ascii=False),
            result_count=len(current_results),
            context_str=context_str,
        )
        r = await sglang_generate_chunk(chunk_idx, GAP_PLAN_SYSTEM_PROMPT, prompt)

        if r is None:
            return []

        parse_failed = False
        missing: List[str] = []
        try:
            result = extract_json(r["text"])
            if isinstance(result, list):
                if not result:
                    raise ValueError("Empty list from LLM output")
                result = result[0]
            if not isinstance(result, dict):
                raise ValueError(f"Expected dict, got {type(result)}: {result}")

            missing_raw = result.get("missing_information")
            if not isinstance(missing_raw, list):
                missing = []
            else:
                missing = TierRetriever._dedupe_preserve_order(missing_raw)
        except Exception as e:
            print(f"[GapPlan chunk {chunk_idx}] parse failed: {e} - using fallback")
            parse_failed = True
            missing = []

        r["role"] = CHUNK_ROLE_GAP_PLAN
        r["qa_index"] = qa_index
        r["parse_failed"] = parse_failed
        extra_results.append(r)
        return missing

    async def tiered_retrieve(query: str, qa_index: int):
        """On-policy async port of TierRetriever._retrieve_with_planning."""
        threshold = getattr(localmem_config, "SEMANTIC_PRUNE_THRESHOLD", 0.0)
        accumulated: List[Any] = []
        searched_required_info: List[str] = []

        # ---- Tier 1: semantic top-K1 ----
        res1 = await semantic_search_async(query, tier_retriever.TIER1_K)
        accumulated = tier_retriever._merge_and_deduplicate_entries(accumulated + [e for e, _ in res1])
        if accumulated and await judge_minimal_async(query, accumulated):
            return accumulated

        # ---- Tier 2: semantic top-K2 ----
        res2 = await semantic_search_async(query, tier_retriever.TIER2_K)
        accumulated = tier_retriever._merge_and_deduplicate_entries(accumulated + [e for e, _ in res2])
        if accumulated and await judge_minimal_async(query, accumulated):
            return accumulated

        # ---- Tier 3: Plan (on-policy) -> 3-layer retrieval ----
        plan = await on_policy_plan(query, qa_index)
        searched_required_info += plan["required_info"]
        semantic_queries = plan["required_info"][:4]
        plan_fallback = semantic_queries == [query]
        sem3, kw3, st3 = await run_standard_layer_async(
            semantic_queries,
            plan["keywords"],
            plan["persons"],
            plan["locations"],
            plan["time_expression"],
            plan["entities"],
            semantic_k=tier_retriever.TIER3_K,
            layer_label="Tier3",
            threshold=threshold,
            skip_semantic=plan_fallback,
        )
        accumulated = tier_retriever._merge_and_deduplicate_entries(accumulated + sem3 + kw3 + st3)
        if accumulated and await judge_minimal_async(query, accumulated):
            return accumulated

        # ---- Tier 4: Gap-Plan (on-policy) -> extended 3-layer retrieval ----
        missing = await on_policy_gap_plan(query, plan["required_info"], searched_required_info, accumulated, qa_index)
        if not missing:
            return accumulated
        searched_required_info += missing
        sem4, kw4, st4 = await run_extended_layer_async(
            missing,
            plan["keywords"],
            plan["persons"],
            plan["locations"],
            plan["time_expression"],
            plan["entities"],
            threshold=threshold,
        )
        accumulated = tier_retriever._merge_and_deduplicate_entries(accumulated + sem4 + kw4 + st4)
        if accumulated and await judge_minimal_async(query, accumulated):
            return accumulated

        # ---- FALLBACK ----
        return accumulated

    metadata = sample.metadata or {}
    qa_list = metadata.get("qa_list", [])
    data_source = metadata.get("data_source", "")
    qa_system_prompt = get_qa_system_prompt(data_source)

    async def answer_question(qa_index, qa):
        question = qa.get("question", "")
        if not question:
            return ""
        contexts = await tiered_retrieve(question, qa_index)
        return await asyncio.to_thread(
            memory_system.answer_generator.generate_answer,
            question,
            contexts,
            qa_system_prompt,
        )

    if qa_list:
        qa_semaphore = asyncio.Semaphore(max(1, int(getattr(args, "localmem_max_qa_concurrency", 4))))

        async def run_question(qa_index, qa):
            async with qa_semaphore:
                return await answer_question(qa_index, qa)

        qa_results = await _gather_or_cancel(*[run_question(i, qa) for i, qa in enumerate(qa_list)])
        for qa, pred_answer in zip(qa_list, qa_results):
            qa["pred_answer"] = str(pred_answer)

    # ------------------------------------------------------------------
    # Assemble sample fields: builder chunks + plan/gap_plan chunks, in
    # ascending chunk_idx order (deterministic, matches valid_chunk_indices).
    # ------------------------------------------------------------------
    all_results = builder_results + extra_results
    all_results.sort(key=lambda r: r["chunk_idx"])

    sample.tokens = [r["tokens"] for r in all_results]
    sample.response_length = [len(r["response_tokens"]) for r in all_results]
    sample.response = [state.tokenizer.decode(r["response_tokens"]) for r in all_results]
    sample.rollout_log_probs = [r["log_probs"] for r in all_results]
    sample.loss_mask = [r["loss_mask"] for r in all_results]

    metadata["pred_entries"] = {r["chunk_idx"]: r.get("entries", []) for r in builder_results}
    metadata["valid_chunk_indices"] = [r["chunk_idx"] for r in all_results]
    metadata["chunk_truncated"] = {r["chunk_idx"]: r["truncated"] for r in all_results}
    metadata["chunk_input_length"] = {r["chunk_idx"]: r["input_length"] for r in all_results}
    metadata["chunk_role"] = {r["chunk_idx"]: r["role"] for r in all_results}
    metadata["chunk_parse_failed"] = {r["chunk_idx"]: r.get("parse_failed", False) for r in all_results}
    # qa_index is only meaningful for plan/gap_plan chunks (which question they
    # belong to). It is stable across GRPO group siblings (same qa_list for the
    # same prompt), unlike chunk_idx which is allocated in async-completion
    # order and therefore NOT comparable position-by-position across siblings.
    metadata["chunk_qa_index"] = {r["chunk_idx"]: r["qa_index"] for r in all_results if "qa_index" in r}

    sample.metadata = metadata
    sample.status = Sample.Status.COMPLETED

    return sample


# ============================================================================
# Reward
# ============================================================================


async def reward_func(args, sample, **kwargs):
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")

    metadata = sample.metadata or {}
    qa_list = metadata.get("qa_list", [])
    data_source = metadata.get("data_source", "")

    # qa_scores[qa_index] = that question's own score. Used by
    # post_process_rewards to attribute Plan/Gap-Plan chunk reward to the
    # SPECIFIC question they served, instead of diluting it with the
    # sample-wide average over every (possibly unrelated) question in
    # qa_list.
    qa_scores: Dict[int, float] = {}

    for idx, qa in enumerate(qa_list):
        question = qa.get("question", "")
        if not question:
            continue

        # NOTE: pass the RAW (not lower-cased / not str-cast) gold answer to
        # compute_score(): some data_source branches (booksum, squad,
        # hotpotqa) rely on `isinstance(gold_answer, list)` / dict-shaped
        # gold answers, which plain compute_f1()-style pre-processing would
        # destroy. compute_score() internally handles per-data_source
        # casing/parsing (including a pubmed-rct exact-match branch, which
        # compute_em()-style scoring is more appropriate for than token-F1).
        raw_gold_answer = qa.get("answer", "")
        pred_answer = str(qa.get("pred_answer", ""))

        print(f"[{idx + 1} / {len(qa_list)}] Scoring QA pair (content omitted from logs)")
        score = compute_score(data_source, pred_answer, raw_gold_answer)
        qa["score"] = score
        qa_scores[idx] = score

    # Average only scored QA pairs so empty questions do not dilute the reward.
    scored_qa = [qa for qa in qa_list if "score" in qa]
    reward = sum(qa["score"] for qa in scored_qa) / len(scored_qa) if scored_qa else 0.0

    print(f"sample_index: {sample.index} -> reward={reward:.3f}")

    metadata["qa_scores"] = qa_scores
    sample.metadata = metadata

    # ------------------------------------------------------------------
    # Multi-Teacher OPD: fetch teacher log-probs for every trainable chunk,
    # routed by chunk_role (builder -> MemoryBuilder-GRPO teacher,
    # plan/gap_plan -> MemoryRetriever-SFT teacher).
    # ------------------------------------------------------------------
    if getattr(args, "use_opd", False):
        valid_indices = metadata.get("valid_chunk_indices", [])
        chunk_role = metadata.get("chunk_role", {})
        tokens_list = sample.tokens if isinstance(sample.tokens, list) else []
        resp_len_list = sample.response_length if isinstance(sample.response_length, list) else []

        if valid_indices and len(tokens_list) == len(valid_indices):
            tasks = []
            for i, orig_idx in enumerate(valid_indices):
                role = chunk_role.get(orig_idx, CHUNK_ROLE_BUILDER)
                teacher_url = _teacher_url_for_role(role)
                tasks.append(_fetch_teacher_log_probs(teacher_url, tokens_list[i], resp_len_list[i]))
            teacher_log_probs = await _gather_or_cancel(*tasks)
            sample.teacher_log_probs = list(teacher_log_probs)
        else:
            raise ValueError(
                "OPD metadata is inconsistent: valid_chunk_indices and response token lists "
                "must have the same length"
            )

    return reward


def post_process_rewards(args, samples: list, **kwargs):
    raw_rewards = [sample.get_reward_value(args) for sample in samples]

    samples_per_group = args.n_samples_per_prompt
    num_full_groups = len(samples) // samples_per_group

    # Step 1: chunk_reward = -1.0 hard penalty on parse failures, else reward_qa.
    # A parseable empty builder array is valid and receives the normal reward.
    for i, s in enumerate(samples):
        meta = s.metadata or {}
        s.metadata = meta
        valid_indices = meta.get("valid_chunk_indices", [])
        chunk_role = meta.get("chunk_role", {})
        chunk_parse_failed = meta.get("chunk_parse_failed", {})
        chunk_qa_index = meta.get("chunk_qa_index", {})
        chunk_truncated = meta.get("chunk_truncated", {})
        qa_scores = meta.get("qa_scores", {})

        n = len(valid_indices)
        if n == 0:
            s.metadata["chunk_reward"] = {}
            continue

        chunk_rewards = {}
        for orig_idx in valid_indices:
            role = chunk_role.get(orig_idx, CHUNK_ROLE_BUILDER)
            if role == CHUNK_ROLE_BUILDER:
                # Builder chunks feed EVERY downstream question, so they are
                # scored with the sample-wide averaged F1 (no single question
                # to attribute to).
                # Do not penalize parseable empty results.
                penalize = bool(chunk_parse_failed.get(orig_idx, False))
                base_reward = raw_rewards[i]
                # A chunk that got cut off (finish_reason == "length") is, by
                # definition, incomplete -- it may have missed information it
                # would have extracted had it not been truncated. Even if it
                # parsed successfully (entries were extracted before the
                # cutoff), discount its reward so the model isn't indifferent
                # between finishing cleanly and running out of budget.
                if not penalize and chunk_truncated.get(orig_idx, False):
                    base_reward = base_reward * BUILDER_TRUNCATION_DISCOUNT
            else:
                # Plan / Gap-Plan chunks serve exactly ONE question -- score
                # them with THAT question's own F1 instead of diluting the
                # signal with the sample-wide average over every (possibly
                # unrelated) question in qa_list. Falls back to the
                # sample-wide average if qa_index/score is unexpectedly
                # missing (e.g. malformed metadata), so we never crash.
                penalize = bool(chunk_parse_failed.get(orig_idx, False))
                qa_idx = chunk_qa_index.get(orig_idx)
                base_reward = qa_scores.get(qa_idx, raw_rewards[i]) if qa_idx is not None else raw_rewards[i]
            cr = -1.0 if penalize else base_reward
            chunk_rewards[orig_idx] = round(cr, 3)

        s.metadata["chunk_reward"] = chunk_rewards

    # Step 2: GRPO group-norm (mean/std across the group), keyed by a
    # *semantically stable* composite key rather than raw chunk_idx.
    #
    # chunk_idx for plan/gap_plan chunks is allocated in async-completion
    # order (see alloc_chunk_idx()), which depends on judge escalation depth
    # and asyncio scheduling -- it is NOT comparable position-by-position
    # across GRPO siblings (sample A's chunk_idx=7 might be "Q3 Plan" while
    # sibling B's chunk_idx=7 is "Q1 Gap-Plan"). Only builder chunk_idx (the
    # dialogue-window index) is stable across siblings, since every sample
    # processes the exact same list of windows in the exact same order.
    #
    # Group key:
    #   builder chunk         -> ("builder", chunk_idx)          [position-stable]
    #   plan / gap_plan chunk -> (role, qa_index)                 [qa_index is
    #                            stable across siblings: qa_list is identical
    #                            for every sample sharing the same prompt]
    def _group_key(meta: Dict[str, Any], orig_idx: int):
        role = meta.get("chunk_role", {}).get(orig_idx, CHUNK_ROLE_BUILDER)
        if role == CHUNK_ROLE_BUILDER:
            return (role, orig_idx)
        qa_index = meta.get("chunk_qa_index", {}).get(orig_idx)
        if qa_index is None:
            # Should not normally happen; fall back to raw position so we
            # never crash, but this chunk will simply not be normalized
            # against a meaningful peer group.
            return (role, orig_idx)
        return (role, qa_index)

    do_norm = (
        args.advantage_estimator in ["grpo", "gspo", "reinforce_plus_plus_baseline"]
        and args.rewards_normalization
        and samples_per_group > 1
    )
    per_sample_normed: Dict[int, Dict[int, float]] = {}
    for g in range(num_full_groups):
        group_slice = range(g * samples_per_group, (g + 1) * samples_per_group)
        key_values: Dict[Any, List[float]] = {}
        for i in group_slice:
            meta = samples[i].metadata or {}
            chunk_rewards = meta.get("chunk_reward", {})
            for orig_idx, cr in chunk_rewards.items():
                key = _group_key(meta, orig_idx)
                key_values.setdefault(key, []).append(cr)

        for key, vals in key_values.items():
            if len(vals) <= 1:
                continue
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            std = var**0.5
            for i in group_slice:
                meta = samples[i].metadata or {}
                chunk_rewards = meta.get("chunk_reward", {})
                for orig_idx, cr in chunk_rewards.items():
                    if _group_key(meta, orig_idx) != key:
                        continue
                    normed = cr
                    if do_norm:
                        normed = cr - mean
                        if args.advantage_estimator in ["grpo", "gspo"] and args.grpo_std_normalization:
                            normed = normed / (std + 1e-6)
                    per_sample_normed.setdefault(i, {})[orig_idx] = normed

    for i, s in enumerate(samples):
        chunk_reward = (s.metadata or {}).get("chunk_reward", {})
        normed_for_sample = per_sample_normed.get(i, {})
        chunk_final_reward = {}
        n = len(chunk_reward)
        for orig_idx, cr in chunk_reward.items():
            # Keep sample-level reward scale independent of how many trainable
            # chunks its rollout emitted, matching localmem_generate.py.
            chunk_final_reward[orig_idx] = normed_for_sample.get(orig_idx, cr) / n
        s.metadata["chunk_final_reward"] = chunk_final_reward

        calls_str = " ".join(f"c{idx}={v:+.3f}" for idx, v in sorted(chunk_final_reward.items()))
        sr = sum(chunk_final_reward.values())
        print(
            f"[sample {s.index}] role={list((s.metadata or {}).get('chunk_role', {}).values())} "
            f"final: {calls_str}  mean={sr:.3f} n={n}"
        )

    sample_rewards = []
    for s in samples:
        chunk_final = (s.metadata or {}).get("chunk_final_reward", {})
        n = len(chunk_final)
        sample_rewards.append(sum(chunk_final.values()) / n if n else 0.0)

    return raw_rewards, sample_rewards
