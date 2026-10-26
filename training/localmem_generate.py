import asyncio
import contextvars
import functools
import time
from collections import defaultdict
from typing import Any

import torch
from slime.rollout.sglang_rollout import GenerateState
from slime.utils.http_utils import post
from slime.utils.types import Sample

import config as localmem_config
from training.eval_utils import compute_f1
from training.localmem import LocalMemSystem
from training.localmem_utils import JSONParseError, parse_llm_response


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
                    await asyncio.to_thread(callback)
            finally:
                _memory_cleanup_callbacks.reset(token)

    return wrapper


try:
    from jinja2 import Template
except ImportError as e:
    raise ImportError("Jinja2 is required. Please install it with: pip install jinja2") from e


# simple jinja template
QWEN_TEMPLATE = """<|im_start|>system
{%- if messages[0]['role'] == 'system' %}
{{- messages[0]['content'] }}
{%- endif %}
<|im_end|>
{%- for message in messages %}
{%- if message['role'] == 'user' %}
<|im_start|>user
{{- message['content'] }}<|im_end|>
{%- elif message['role'] == 'assistant' %}
<|im_start|>assistant
{{- message['content'] }}<|im_end|>
{%- endif %}
{%- endfor %}
<|im_start|>assistant
"""


def format_conversation(messages: list[dict[str, Any]]) -> str:
    template = Template(QWEN_TEMPLATE)
    return template.render(messages=messages)


def get_qa_system_prompt(data_source: str) -> str:
    if data_source == "booksum" or "sum" in data_source:
        # Prompt for keyword extraction.
        return (
            "You are a helpful assistant with access to comprehensive book summaries stored in your memory. "
            "Use the information from the provided context to answer questions about the book content. "
            "IMPORTANT: Your answer must be a compact list of keywords and key entities only. "
            "Do NOT write full sentences or narrative summaries. "
            "Output should be comma-separated phrases, focus on plot-level concepts: main characters, key events, relationships, and themes. "
            "Do NOT output low-level nouns, dates, times, or calendar references unless explicitly required. "
            "Prioritize named entities and story-critical concepts. "
            "Be exhaustive but keep only high-level semantic concepts."
        )
    elif "icl" in data_source or data_source.startswith("pubmed"):
        return (
            "You are a helpful assistant specialized in test-time learning classification. "
            "Based on the provided context and examples, learn the classification patterns and classify new content according to the established patterns. "
            "When providing classification answers, the field 'answer' must be a single number representing the classification category."
        )
    elif data_source == "lme_train" or data_source.startswith("longmemeval_s"):
        return (
            "You are a helpful assistant with access to personalized information about the user. "
            "Use the information from the provided context to answer questions in a personalized manner. "
            "Make sure to recall and utilize the user's personal information correctly in your responses."
        )
    else:
        return (
            "You are a helpful assistant. Answer the question as accurately as possible based on the provided context. "
            "Be concise and focus on providing the most relevant information."
        )


# TODO: Share the worker across generate calls to limit add_entries concurrency across samples.
class MemoryWorker:
    def __init__(
        self,
        vector_store,
        batch_size=64,
        flush_interval=2.0,
        max_queue_size=10000,
    ):
        self.vector_store = vector_store
        self.batch_size = batch_size
        self.flush_interval = flush_interval

        self.queue = asyncio.Queue(maxsize=max_queue_size)
        self.worker_task = None

        self._pending_put_tasks = set()
        self._stopped = False

    def start(self):
        if self.worker_task is None:
            self.worker_task = asyncio.create_task(self._worker_loop())

    def submit_entries(self, entries):
        if not entries:
            return

        try:
            self.queue.put_nowait(entries)

        except asyncio.QueueFull:
            task = asyncio.create_task(self.queue.put(entries))
            self._pending_put_tasks.add(task)
            task.add_done_callback(self._pending_put_tasks.discard)

    async def stop(self):
        if self._stopped:
            return

        self._stopped = True

        if self._pending_put_tasks:
            await asyncio.gather(
                *self._pending_put_tasks,
                return_exceptions=True,
            )

        await self.queue.put(None)

        if self.worker_task:
            await self.worker_task

    async def _worker_loop(self):
        print("[MemoryWorker] started")

        batch = []

        while True:
            try:
                item = await asyncio.wait_for(
                    self.queue.get(),
                    timeout=self.flush_interval,
                )
            except asyncio.TimeoutError:
                item = "__flush__"

            if item is None:
                if batch:
                    await self._flush(batch)
                break

            if item == "__flush__":
                if batch:
                    await self._flush(batch)
                    batch.clear()
                continue

            batch.extend(item)

            if len(batch) >= self.batch_size:
                await self._flush(batch)
                batch.clear()

        print("[MemoryWorker] stopped")

    async def _flush(self, batch):
        if not batch:
            return

        t0 = time.time()

        print(f"[MemoryWorker] flushing {len(batch)} entries")

        try:
            await asyncio.to_thread(self.vector_store.add_entries, batch)
        except Exception:
            # Propagate persistence failures so rollout generation is not
            # marked successful with missing memories.
            raise

        print(f"[MemoryWorker] flush done {time.time() - t0:.2f}s")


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

    chunks = sample.prompt if isinstance(sample.prompt, list) else [sample.prompt]

    system_prompt = (
        "You are a professional information extraction assistant, "
        "skilled at extracting structured, unambiguous information from conversations. "
        "You must output valid JSON format."
    )

    async def process_chunk(chunk_idx, chunk):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": chunk},
        ]

        prompt_text = format_conversation(messages)

        prompt_token_ids = state.tokenizer(
            prompt_text,
            add_special_tokens=False,
        )["input_ids"]

        payload = {
            "input_ids": prompt_token_ids,
            "sampling_params": sampling_params,
            "return_logprob": True,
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

        parse_failed = False
        try:
            # An empty JSON array is also a successful extraction.
            entries = parse_llm_response(cur_text, strict=True)
        except JSONParseError:
            entries = []
            parse_failed = True

        if parse_failed:
            print(f"[{sample.index} - {chunk_idx}] failed to generate Memory (response omitted from logs)")
        else:
            print(f"[{sample.index} - {chunk_idx}] generated {len(entries)} Memory")

        if "output_token_logprobs" in output["meta_info"]:
            token_logprobs = output["meta_info"]["output_token_logprobs"]

            cur_token_ids = [x[1] for x in token_logprobs]
            cur_log_probs = [x[0] for x in token_logprobs]

        else:
            cur_token_ids = state.tokenizer(
                cur_text,
                add_special_tokens=False,
            )["input_ids"]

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
            "all_entries": entries or [],
            "entries": [e._to_dict() for e in entries] if entries else [],
            "parse_failed": parse_failed,
            "truncated": is_truncated,
            "input_length": len(prompt_token_ids),
        }

    chunk_semaphore = asyncio.Semaphore(max(1, int(getattr(args, "localmem_max_chunk_concurrency", 8))))

    async def run_chunk(chunk_idx, chunk):
        async with chunk_semaphore:
            return await process_chunk(chunk_idx, chunk)

    results = await _gather_or_cancel(*[run_chunk(i, chunk) for i, chunk in enumerate(chunks)])

    results = [r for r in results if r is not None]

    all_entries = []
    for r in results:
        all_entries.extend(r["all_entries"])

    if all_entries:
        start_time = time.time()
        await asyncio.to_thread(memory_system.vector_store.add_entries, all_entries)
        print(f"[{sample.index}] Adding {len(all_entries)} Memory cost {time.time() - start_time} s")

    sample.tokens = [r["tokens"] for r in results]

    sample.response_length = [len(r["response_tokens"]) for r in results]

    sample.response = [state.tokenizer.decode(r["response_tokens"]) for r in results]

    sample.rollout_log_probs = [r["log_probs"] for r in results]

    sample.loss_mask = [r["loss_mask"] for r in results]

    metadata = sample.metadata or {}

    metadata["pred_entries"] = {r["chunk_idx"]: r["entries"] for r in results}

    metadata["valid_chunk_indices"] = [r["chunk_idx"] for r in results]

    metadata["chunk_truncated"] = {r["chunk_idx"]: r["truncated"] for r in results}

    metadata["chunk_parse_failed"] = {r["chunk_idx"]: r["parse_failed"] for r in results}

    metadata["chunk_input_length"] = {r["chunk_idx"]: r["input_length"] for r in results}

    await asyncio.to_thread(memory_system.vector_store.optimize)
    qa_list = metadata.get("qa_list", [])
    data_source = metadata.get("data_source", "")
    qa_system_prompt = get_qa_system_prompt(data_source)

    if qa_list:

        async def answer_question(qa):
            question = qa.get("question", "")
            if not question:
                return ""
            contexts = await asyncio.to_thread(memory_system.hybrid_retriever.retrieve, question)
            return await asyncio.to_thread(
                memory_system.answer_generator.generate_answer,
                question,
                contexts,
                qa_system_prompt,
            )

        qa_semaphore = asyncio.Semaphore(max(1, int(getattr(args, "localmem_max_qa_concurrency", 4))))

        async def run_question(qa):
            async with qa_semaphore:
                return await answer_question(qa)

        qa_results = await _gather_or_cancel(*[run_question(qa) for qa in qa_list])

        for qa, pred_answer in zip(qa_list, qa_results):
            qa["pred_answer"] = str(pred_answer)

    sample.metadata = metadata
    sample.status = Sample.Status.COMPLETED

    return sample


async def reward_func(args, sample, **kwargs):
    if not isinstance(sample, Sample):
        raise TypeError("Sample must be an instance of Sample class.")

    metadata = sample.metadata or {}
    qa_list = metadata.get("qa_list", [])

    for idx, qa in enumerate(qa_list):
        question = qa.get("question", "")
        expected_answer = qa.get("answer", "").lower()
        pred_answer = qa.get("pred_answer", "").lower()

        if not question:
            continue

        print(f"[{idx + 1} / {len(qa_list)}] Scoring QA pair (content omitted from logs)")
        score = compute_f1(pred_answer, expected_answer)
        qa["score"] = score

    # Average only scored QA pairs so empty questions do not dilute the reward.
    scored_qa = [qa for qa in qa_list if "score" in qa]
    reward = sum(qa["score"] for qa in scored_qa) / len(scored_qa) if scored_qa else 0.0

    print(f"sample_index: {sample.index} -> reward={reward:.3f}")

    return reward


def post_process_rewards(args, samples: list[Sample], **kwargs):
    raw_rewards = [sample.get_reward_value(args) for sample in samples]

    samples_per_group = args.n_samples_per_prompt
    num_full_groups = len(samples) // samples_per_group

    # Step 1: chunk_reward = -1.0 hard penalty if extraction FAILED (output
    # could not be parsed into valid JSON entries), else the QA reward.
    # Genuinely empty windows (valid, parseable [] output) are NOT penalized.
    combined_rewards = []
    for i, s in enumerate(samples):
        meta = s.metadata or {}
        valid_indices = meta.get("valid_chunk_indices", [])
        pred_entries = meta.get("pred_entries", {})

        n = len(valid_indices)
        if n == 0:
            s.metadata["chunk_reward"] = {}
            combined_rewards.append(raw_rewards[i])
            continue

        chunk_rewards: dict[int, float] = {}
        for orig_idx in valid_indices:
            # Do not penalize parseable empty results.
            if meta.get("chunk_parse_failed", {}).get(orig_idx):
                cr = -1.0
            else:
                cr = raw_rewards[i]

            cr = round(cr, 3)  # Round tiny F1 differences to avoid unstable group normalization.
            print(
                f"[sample {s.index} - chunk {orig_idx}] QA Reward={raw_rewards[i] if pred_entries.get(orig_idx) else 0.0}, Final Chunk Reward={cr}"
            )
            chunk_rewards[orig_idx] = cr

        s.metadata["chunk_reward"] = chunk_rewards
        combined_rewards.append(sum(chunk_rewards.values()) / n)

    # Step 2: Normalize GRPO rewards per orig_chunk_idx within each group.
    do_norm = (
        args.advantage_estimator in ["grpo", "gspo", "reinforce_plus_plus_baseline"]
        and args.rewards_normalization
        and samples_per_group > 1
    )

    for g in range(num_full_groups):
        group = samples[g * samples_per_group : (g + 1) * samples_per_group]

        chunk_group: dict[int, list] = defaultdict(list)
        for i, s in enumerate(group):
            for orig_idx, cr in (s.metadata or {}).get("chunk_reward", {}).items():
                chunk_group[orig_idx].append((i, cr))

        for orig_idx, pairs in chunk_group.items():
            sample_indices, rewards = zip(*pairs)
            t = torch.tensor(list(rewards), dtype=torch.float)
            if do_norm and len(pairs) > 1:
                t = t - t.mean()
                if args.advantage_estimator in ["grpo", "gspo"] and args.grpo_std_normalization:
                    t = t / (t.std() + 1e-6)
            for j, sample_idx in enumerate(sample_indices):
                s = group[sample_idx]
                n = max(len((s.metadata or {}).get("valid_chunk_indices", [])), 1)
                s.metadata.setdefault("chunk_final_reward", {})[orig_idx] = t[j].item() / n

    # For an incomplete trailing group, use chunk_reward / n without group normalization.
    for s in samples[num_full_groups * samples_per_group :]:
        print(f"sample {s.index}: no group")
        chunk_rewards = (s.metadata or {}).get("chunk_reward", {})
        n = max(len((s.metadata or {}).get("valid_chunk_indices", [])), 1)
        s.metadata = s.metadata or {}
        s.metadata["chunk_final_reward"] = {k: v / n for k, v in chunk_rewards.items()}

    # Sum final chunk rewards for sample-level logging and the rollout.py fallback.
    sample_rewards = []
    for i, s in enumerate(samples):
        chunk_final = (s.metadata or {}).get("chunk_final_reward", {})
        sr = sum(chunk_final.values()) if chunk_final else combined_rewards[i]
        sample_rewards.append(sr)

    return raw_rewards, sample_rewards
