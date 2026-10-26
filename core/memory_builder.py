"""
Memory Builder
Stage 1: Semantic Structured Compression (Section 3.1)
& Stage 2: Online Semantic Synthesis (Section 3.2)
Implements:
- Implicit semantic density gating: Φ_gate(W) → {m_k} (filters low-density windows)
- Sliding window processing for dialogue segmentation
- Generates compact memory units with resolved coreferences and absolute timestamps
"""

import concurrent.futures
import json
import os
import threading
from typing import List

from database.vector_store import VectorStore
from models.memory_entry import Dialogue, MemoryEntry
from utils.llm_client import LLMClient


class MemoryBuilder:
    """
    Memory Builder - Semantic Structured Compression (Section 3.1)

    Core Functions:
    1. Sliding window segmentation
    2. Implicit semantic density gating: Φ_gate(W) → {m_k}
    3. Multi-view indexing: I(m_k) = {s_k, l_k, r_k}
    4. Intra-session consolidation during write (Section 3.2): by generating enough memory entries to ensure ALL information is captured
    """

    def __init__(
        self,
        config,
        llm_client: LLMClient,
        vector_store: VectorStore,
        window_size: int = None,
        enable_parallel_processing: bool = False,
        max_parallel_workers: int = 3,
    ):
        self.config = config
        self.llm_client = llm_client
        self.vector_store = vector_store
        self.window_size = window_size or config.WINDOW_SIZE
        self.overlap_size = getattr(config, "OVERLAP_SIZE", 0)
        # step_size is how far the window advances each iteration; overlap retains
        # the last overlap_size dialogues so the next window has continuity context
        self.step_size = max(1, self.window_size - self.overlap_size)

        self.save_dir = getattr(config, "SAVE_DIR", "./results")
        self._save_lock = threading.Lock()

        # Token-based window config_v3uration
        self.use_token_window = getattr(config, "USE_TOKEN_WINDOW", False)
        self.window_token_size = getattr(config, "WINDOW_TOKEN_SIZE", 2000)
        self.buffer_token_count = 0  # Track total tokens in buffer
        try:
            import tiktoken

            self.encoder = tiktoken.get_encoding("cl100k_base")
        except ImportError:
            self.encoder = None

        # Use config values as default if not explicitly provided
        self.enable_parallel_processing = (
            enable_parallel_processing
            if enable_parallel_processing is not None
            else getattr(config, "ENABLE_PARALLEL_PROCESSING", True)
        )
        self.max_parallel_workers = (
            max_parallel_workers if max_parallel_workers is not None else getattr(config, "MAX_PARALLEL_WORKERS", 4)
        )

        # Multi-instance URL support for load balancing
        self._memory_builder_urls = getattr(config, "MEMORY_BUILDER_URLS", None)
        self._url_index = 0
        self._url_lock = None

        if self._memory_builder_urls and len(self._memory_builder_urls) > 0:
            self._url_lock = threading.Lock()
            # Create multiple LLM clients for load balancing
            self._llm_clients = []
            for url in self._memory_builder_urls:
                self._llm_clients.append(
                    LLMClient(
                        config=config,
                        base_url=url,
                        enable_thinking=False,
                        use_streaming=False,
                    )
                )
        else:
            self._llm_clients = None

        # Dialogue buffer
        self.dialogue_buffer: List[Dialogue] = []
        self.processed_count = 0
        self.sample_idx = 0
        self.next_dialogue_id = 1
        # Previous window entries (for context)
        self.previous_entries: List[MemoryEntry] = []

    def _get_llm_client(self) -> LLMClient:
        """Get next LLM client using round-robin for load balancing."""
        if self._llm_clients is None or len(self._llm_clients) == 0:
            return self.llm_client

        if self._url_lock is None:
            return self._llm_clients[0]

        with self._url_lock:
            client = self._llm_clients[self._url_index]
            self._url_index = (self._url_index + 1) % len(self._llm_clients)
            return client

    def reset(self):
        """
        Reset per-conversation mutable state.

        Called when the same LocalMemSystem is reused across multiple
        independent samples (e.g. LongMemEval full-pipeline mode) so that
        dialogue_buffer / previous_entries / processed_count from the previous
        sample do not leak into the next one (previous_entries in particular
        is injected into the next sample's extraction prompt, which would
        contaminate memory building).
        """
        self.dialogue_buffer = []
        self.processed_count = 0
        self.previous_entries = []
        self.buffer_token_count = 0
        self.sample_idx = 0
        self.next_dialogue_id = 1

    def _estimate_tokens(self, text: str) -> int:
        if self.encoder:
            return len(self.encoder.encode(text, disallowed_special=()))
        return len(text.split())

    def _get_dialogue_tokens(self, dialogue: Dialogue) -> int:
        """Calculate token count for a single dialogue."""
        text = (
            f"[{dialogue.timestamp}] {dialogue.speaker}: {dialogue.content}"
            if dialogue.timestamp
            else f"{dialogue.speaker}: {dialogue.content}"
        )
        return self._estimate_tokens(text)

    def _calculate_token_step_size(self, dialogues: List[Dialogue]) -> int:
        if not dialogues:
            return 1

        token_budget = self.window_token_size
        count = 0
        tokens = 0
        for d in dialogues:
            dialogue_tokens = self._get_dialogue_tokens(d)
            if tokens + dialogue_tokens > token_budget:
                break
            tokens += dialogue_tokens
            count += 1

        return max(1, count)

    def add_dialogue(self, dialogue: Dialogue, auto_process: bool = True):
        self.next_dialogue_id = max(self.next_dialogue_id, dialogue.dialogue_id + 1)
        self.dialogue_buffer.append(dialogue)
        tokens = self._get_dialogue_tokens(dialogue)
        self.buffer_token_count += tokens

        if not auto_process:
            return

        if self.use_token_window:
            if self.buffer_token_count >= self.window_token_size:
                self.process_window()
        else:
            if len(self.dialogue_buffer) >= self.window_size:
                self.process_window()

    def add_dialogues(self, sample_idx, dialogues: List[Dialogue], auto_process: bool = True):
        self.sample_idx = sample_idx
        if dialogues:
            self.next_dialogue_id = max(self.next_dialogue_id, max(d.dialogue_id for d in dialogues) + 1)
        if self.enable_parallel_processing:
            if self.use_token_window:
                total_tokens = sum(self._get_dialogue_tokens(d) for d in dialogues)
                if total_tokens > self.window_token_size * 2:
                    self.add_dialogues_parallel(dialogues)
                    return
            else:
                if len(dialogues) > self.window_size * 2:
                    self.add_dialogues_parallel(dialogues)
                    return

        for dialogue in dialogues:
            self.add_dialogue(dialogue, auto_process=auto_process)

    def process_window(self):
        if not self.dialogue_buffer:
            return

        if self.use_token_window:
            window = []
            window_tokens = 0

            for dialogue in self.dialogue_buffer:
                tokens = self._get_dialogue_tokens(dialogue)

                # Keep at least one item.
                if window and window_tokens + tokens > self.window_token_size:
                    break

                window.append(dialogue)
                window_tokens += tokens

            self.dialogue_buffer = self.dialogue_buffer[len(window) :]
            self.buffer_token_count -= window_tokens

        else:
            window = self.dialogue_buffer[: self.window_size]
            self.dialogue_buffer = self.dialogue_buffer[self.step_size :]

            window_tokens = sum(self._get_dialogue_tokens(d) for d in window)
            self.buffer_token_count -= sum(self._get_dialogue_tokens(d) for d in window[: self.step_size])

        print(
            f"\nProcessing window: {len(window)} dialogues, ~{window_tokens} tokens "
            f"(processed {self.processed_count} so far)"
        )

        entries = self._generate_memory_entries(window)

        if entries:
            self.vector_store.add_entries(entries)
            self.previous_entries = entries
            self.processed_count += len(window)

        print(f"Generated {len(entries)} memory entries")

    def process_remaining(self):
        while self.dialogue_buffer:
            print(f"\nProcessing remaining dialogues: {len(self.dialogue_buffer)}")
            self.process_window()

    def _generate_memory_entries(self, dialogues: List[Dialogue], previous_context: str = "") -> List[MemoryEntry]:
        """
        Implicit Semantic Density Gating (Section 3.1)
        Φ_gate(W) → {m_k}, generates compact memory units from dialogue window
        """
        dialogue_text = "\n".join([str(d) for d in dialogues])
        dialogue_ids = [d.dialogue_id for d in dialogues]

        prompt = self._build_extraction_prompt(dialogue_text, previous_context)

        messages = [
            {
                "role": "system",
                "content": "You are a professional information extraction assistant, skilled at extracting structured, unambiguous information from conversations. You must output valid JSON format.",
            },
            {"role": "user", "content": prompt},
        ]

        max_retries = 3
        response = ""
        usage = None
        for attempt in range(max_retries):
            try:
                response_format = None
                if hasattr(self.config, "USE_JSON_FORMAT") and self.config.USE_JSON_FORMAT:
                    response_format = {"type": "json_object"}

                # Use load-balanced LLM client if multi-instance mode is enabled
                llm_client = self._get_llm_client()
                response, usage = llm_client.chat_completion(
                    messages, temperature=0.1, response_format=response_format
                )
                print(
                    "Generate cost: "
                    f"{getattr(usage, 'prompt_tokens', 0)} input tokens, "
                    f"{getattr(usage, 'completion_tokens', 0)} output tokens."
                )

                entries = self._parse_llm_response(response, dialogue_ids)

                save_entries = [entry._to_dict() for entry in entries]
                save_path = f"{self.save_dir}/memory_builder.jsonl"
                save_dir = os.path.dirname(save_path)
                os.makedirs(save_dir, exist_ok=True)
                record = {
                    "messages": messages,
                    "response": response,
                    "entries": save_entries,
                    "sample_idx": self.sample_idx,
                    "dialogue_ids": dialogue_ids,
                    "prompt_tokens": getattr(usage, "prompt_tokens", 0),
                    "completion_tokens": getattr(usage, "completion_tokens", 0),
                    "total_tokens": getattr(usage, "total_tokens", 0),
                }
                # Parallel window processing shares one JSONL output. Keep the
                # complete record write atomic with respect to other workers.
                with self._save_lock, open(save_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

                return entries

            except Exception as e:
                if attempt < max_retries - 1:
                    print(f"Attempt {attempt + 1}/{max_retries} failed to parse LLM response: {e}")
                    print(f"response_length={len(response)}; response content omitted from logs")
                    print("Retrying...")
                else:
                    print(f"All {max_retries} attempts failed to parse LLM response: {e}")
                    print(f"response_length={len(response)}; response content omitted from logs")
                    return []

    def _build_extraction_prompt(
        self,
        dialogue_text: str,
        previous_context: str = "",
    ) -> str:
        """
        Build LLM extraction prompt
        """
        return f"""
Your task is to extract all valuable information from the following dialogues and convert them into structured memory entries.

[Current Window Dialogues]
{dialogue_text}
{previous_context}

[Requirements]
1. **Complete Coverage**: Generate enough memory entries to ensure ALL information in the dialogues is captured
2. **Force Disambiguation**: Absolutely PROHIBIT using pronouns (he, she, it, they, this, that) and relative time (yesterday, today, last week, tomorrow)
3. **Lossless Information**: Each entry's lossless_restatement must be a complete, independent, understandable sentence
4. **Precise Extraction**:
   - keywords: Core keywords (names, places, entities, topic words)
   - timestamp: Absolute time in ISO 8601 format (if explicit time mentioned in dialogue)
   - location: Specific location name (if mentioned)
   - persons: All person names mentioned
   - entities: Companies, products, organizations, etc.
   - topic: The topic of this information

[Output Format]
Return a JSON array, each element is a memory entry:

```json
[
  {{
    "lossless_restatement": "Complete unambiguous restatement (must include all subjects, objects, time, location, etc.)",
    "keywords": ["keyword1", "keyword2", ...],
    "timestamp": "YYYY-MM-DDTHH:MM:SS or null",
    "location": "location name or null",
    "persons": ["name1", "name2", ...],
    "entities": ["entity1", "entity2", ...],
    "topic": "topic phrase"
  }},
  ...
]
```

[Example]
Dialogues:
[2025-11-15T14:30:00] Alice: Bob, let's meet at Starbucks tomorrow at 2pm to discuss the new product
[2025-11-15T14:31:00] Bob: Okay, I'll prepare the materials

Output:
```json
[
  {{
    "lossless_restatement": "Alice suggested at 2025-11-15T14:30:00 to meet with Bob at Starbucks on 2025-11-16T14:00:00 to discuss the new product.",
    "keywords": ["Alice", "Bob", "Starbucks", "new product", "meeting"],
    "timestamp": "2025-11-16T14:00:00",
    "location": "Starbucks",
    "persons": ["Alice", "Bob"],
    "entities": ["new product"],
    "topic": "Product discussion meeting arrangement"
  }},
  {{
    "lossless_restatement": "Bob agreed to attend the meeting and committed to prepare relevant materials.",
    "keywords": ["Bob", "prepare materials", "agree"],
    "timestamp": null,
    "location": null,
    "persons": ["Bob"],
    "entities": [],
    "topic": "Meeting preparation confirmation"
  }}
]
```

Now process the above dialogues. Return ONLY the JSON array, no other explanations.
"""

    def _parse_llm_response(self, response: str, dialogue_ids: List[int]) -> List[MemoryEntry]:
        """
        Parse LLM response to MemoryEntry list
        """
        # Extract JSON
        data = self.llm_client.extract_json(response)

        if not isinstance(data, list):
            raise ValueError(f"Expected JSON array but got: {type(data)}")

        entries = []
        for item in data:
            # Normalize location: ensure it's a string, not a list
            location = item.get("location")
            if isinstance(location, list):
                location = str(location)

            # Normalize persons: ensure it's a list of strings
            persons = item.get("persons", [])
            if isinstance(persons, str):
                persons = [persons] if persons else []

            # Normalize entities: ensure it's a list of strings
            entities = item.get("entities", [])
            if isinstance(entities, str):
                entities = [entities] if entities else []

            # Normalize keywords: ensure it's a list of strings
            keywords = item.get("keywords", [])
            if isinstance(keywords, str):
                keywords = [keywords] if keywords else []

            entry = MemoryEntry(
                lossless_restatement=item["lossless_restatement"],
                keywords=keywords,
                timestamp=item.get("timestamp"),
                location=location,  # location is a list of strings.
                persons=persons,
                entities=entities,
                topic=item.get("topic"),
            )
            entries.append(entry)

        return entries

    def add_dialogues_parallel(self, dialogues: List[Dialogue]):
        """
        Parallel processing version (supports both token & count window correctly)
        """
        pre_existing = list(self.dialogue_buffer)

        try:
            self.dialogue_buffer.extend(dialogues)

            # Overlapping windows need entries from their predecessor to avoid
            # duplicate extraction, so they cannot be generated concurrently.
            if not self.use_token_window and self.overlap_size:
                self.process_remaining()
                return

            windows_to_process = []

            if self.use_token_window:
                # Token window without overlap.
                buffer = self.dialogue_buffer

                while buffer:
                    window = []
                    tokens = 0

                    for d in buffer:
                        t = self._get_dialogue_tokens(d)

                        if window and tokens + t > self.window_token_size:
                            break

                        window.append(d)
                        tokens += t

                    windows_to_process.append(window)
                    buffer = buffer[len(window) :]

            else:
                # Dialogue-count window with overlap.
                pos = 0
                buf = self.dialogue_buffer

                while pos < len(buf):
                    window = buf[pos : pos + self.window_size]
                    if not window:
                        break

                    windows_to_process.append(window)

                    if len(window) < self.window_size:
                        break  # Last chunk.

                    pos += self.step_size

            # Clear the buffer after handing all windows to parallel workers.
            self.dialogue_buffer = []
            self.buffer_token_count = 0

            if windows_to_process:
                print(f"\n[Parallel] {len(windows_to_process)} windows, {self.max_parallel_workers} workers")

                self._process_windows_parallel(windows_to_process)

        except Exception as e:
            print(f"[Parallel] Failed: {e}, fallback to sequential")

            if not self.dialogue_buffer:
                self.dialogue_buffer = pre_existing + list(dialogues)
                self.buffer_token_count = sum(self._get_dialogue_tokens(d) for d in self.dialogue_buffer)

            self.process_remaining()

    def _process_windows_parallel(self, windows: List[List[Dialogue]]):
        all_entries = []
        last_window_entries = []

        previous_context = ""
        if self.previous_entries:
            previous_context = "\n[Previous Window Memory Entries (for reference to avoid duplication)]\n"
            for entry in self.previous_entries[:3]:
                previous_context += f"- {entry.lossless_restatement}\n"

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_parallel_workers) as executor:
            future_to_window = {}
            futures = []
            for i, window in enumerate(windows):
                future = executor.submit(
                    self._generate_memory_entries_worker,
                    window,
                    i + 1,
                    previous_context,
                )
                future_to_window[future] = i
                futures.append(future)

            for future in concurrent.futures.as_completed(futures):
                try:
                    entries = future.result()
                    all_entries.extend(entries)

                    window_idx = future_to_window[future]
                    if window_idx == len(windows) - 1:
                        last_window_entries = entries

                    print(f"[Parallel] Window {window_idx + 1} done: {len(entries)} entries")

                except Exception as e:
                    print(f"[Parallel] Window failed: {e}")

        if all_entries:
            print(f"\n[Parallel] Storing {len(all_entries)} entries...")
            self.vector_store.add_entries(all_entries)

            if self.use_token_window:
                self.processed_count += sum(len(w) for w in windows)
            else:
                # Count only the step_size advance when windows overlap.
                self.processed_count += sum(min(len(w), self.step_size) for w in windows)

            # Use the final window results as context.
            if last_window_entries:
                self.previous_entries = last_window_entries[-10:]

        print(f"[Parallel] Done {len(windows)} windows")

    def _generate_memory_entries_worker(
        self, window: List[Dialogue], window_num: int, previous_context: str
    ) -> List[MemoryEntry]:
        """
        Worker function for parallel processing of a single batch (full window or remaining dialogues)
        """
        batch_size = len(window)
        batch_type = "full window" if batch_size == self.window_size else "remaining batch"
        print(f"[Worker {window_num}] Processing {batch_type} with {batch_size} dialogues")

        entries = self._generate_memory_entries(window, previous_context)
        print(f"[Worker {window_num}] Generated {len(entries)} entries")
        return entries
