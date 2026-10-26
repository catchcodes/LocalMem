"""
Tier Retriever - 4-Tier + FALLBACK Escalation Retrieval

Tier ladder:
    Tier 1: semantic(k=5) → Judge
    Tier 2: semantic(k=25) → Judge
    Tier 3: Planner → required_info → 3-layer → Judge
    Tier 4: Gap Planner → missing_information → 3-layer → Judge
    FALLBACK: return accumulated, last_status="fallback"
"""

import concurrent.futures
import json
import os
import re
import threading
import time
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple

import dateparser

from core.prompts import GAP_PLAN_PROMPT, MINIMAL_JUDGE_PROMPT, PLAN_ONLY_PROMPT
from database.vector_store import VectorStore
from models.memory_entry import MemoryEntry
from utils.llm_client import LLMClient


class TierRetriever:
    """
    Tiered escalation retriever — 4-tier + FALLBACK variant.

    Tier 1: semantic(k=5) → Judge
    Tier 2: semantic(k=25) → Judge
    Tier 3: Planner → required_info → 3-layer → Judge
    Tier 4: Gap Planner → missing_information → 3-layer → Judge
    FALLBACK: return accumulated, last_status="fallback"

    Standalone version: does not inherit from HybridRetriever or
    HybridRetrieverV4.  All required base-class behavior (initialization,
    semantic search helper, dedup, time parsing) is inlined here.
    """

    # Per-tier semantic top_k.
    TIER1_K = 15
    TIER2_K = 25
    TIER3_K = 25
    TIER4_K = 50
    TIER5_K = 75

    # Tier 4 extended keyword / structured top_k.
    TIER4_KW_K = 25
    TIER4_STRUCT_K = 25

    TIER_NAMES = ("TIER1", "TIER2", "TIER3", "TIER4", "TIER5", "FALLBACK")

    def __init__(
        self,
        config,
        llm_client: LLMClient,
        vector_store: VectorStore,
        judge_llm_client: LLMClient = None,
        semantic_top_k: int = None,
        keyword_top_k: int = None,
        structured_top_k: int = None,
        enable_parallel_retrieval: bool = True,
        max_retrieval_workers: int = 3,
        max_tier: int = None,
    ):
        self.config = config
        self.llm_client = llm_client
        self.vector_store = vector_store
        # A separate judge is optional. Falling back to the retriever client
        # keeps the class usable for local training and small deployments.
        self.judge_llm_client = judge_llm_client or llm_client
        self.semantic_top_k = semantic_top_k or config.SEMANTIC_TOP_K
        self.keyword_top_k = keyword_top_k or config.KEYWORD_TOP_K
        self.structured_top_k = structured_top_k or config.STRUCTURED_TOP_K
        if max_tier is None:
            max_tier = getattr(config, "MAX_TIER", None)
        if max_tier is None:
            max_tier = 4
        self.max_tier = max(1, int(max_tier))

        self.enable_planning = getattr(config, "ENABLE_PLANNING", True)
        self.enable_parallel_retrieval = (
            enable_parallel_retrieval
            if enable_parallel_retrieval is not None
            else getattr(config, "ENABLE_PARALLEL_RETRIEVAL", True)
        )
        self.max_retrieval_workers = (
            max_retrieval_workers if max_retrieval_workers is not None else getattr(config, "MAX_RETRIEVAL_WORKERS", 3)
        )

        self._request_state = threading.local()
        self._stats_lock = threading.Lock()
        self.last_status: str = "ok"
        self.last_tier: str = ""
        self.last_timing: Dict[str, float] = {}
        # Per-question timing state. Questions can call this retriever in
        # parallel, so shared timing attributes cannot be used here.
        self._timing_local = threading.local()
        self.tier_history: List[Dict[str, Any]] = []
        self.tier_f1_buckets: Dict[str, List[float]] = {name: [] for name in self.TIER_NAMES}

        # Multi-instance retriever URL support for load balancing.
        self._retrieval_urls = getattr(config, "RETRIEVAL_URLS", None)
        self._url_index = 0
        self._url_lock = None
        self._llm_clients = None

        if self._retrieval_urls and len(self._retrieval_urls) > 0:
            self._url_lock = threading.Lock()
            self._llm_clients = []
            for url in self._retrieval_urls:
                self._llm_clients.append(
                    LLMClient(
                        config=config,
                        base_url=url,
                        enable_thinking=False,
                        use_streaming=False,
                    )
                )

    @property
    def last_status(self) -> str:
        return getattr(self._request_state, "last_status", "ok")

    @last_status.setter
    def last_status(self, value: str) -> None:
        self._request_state.last_status = value

    @property
    def last_tier(self) -> str:
        return getattr(self._request_state, "last_tier", "")

    @last_tier.setter
    def last_tier(self, value: str) -> None:
        self._request_state.last_tier = value

    @property
    def last_timing(self) -> Dict[str, float]:
        return getattr(self._request_state, "last_timing", {})

    @last_timing.setter
    def last_timing(self, value: Dict[str, float]) -> None:
        self._request_state.last_timing = value

    @property
    def _active_tier(self) -> Optional[str]:
        return getattr(self._request_state, "active_tier", None)

    @_active_tier.setter
    def _active_tier(self, value: Optional[str]) -> None:
        self._request_state.active_tier = value

    def _get_llm_client(self) -> LLMClient:
        """Get next retriever LLM client using round-robin for load balancing."""
        if self._llm_clients is None or len(self._llm_clients) == 0:
            return self.llm_client

        if self._url_lock is None:
            return self._llm_clients[0]

        with self._url_lock:
            client = self._llm_clients[self._url_index]
            self._url_index = (self._url_index + 1) % len(self._llm_clients)
            return client

    def get_last_call_timing(self) -> Dict[str, float]:
        """Return timing for the most recent retrieve call on this thread."""
        return {
            "judge_time": float(getattr(self._timing_local, "judge_time", 0.0)),
        }

    # ------------------------------------------------------------------
    # Inlined base-class helpers (from HybridRetriever)
    # ------------------------------------------------------------------

    def retrieve(self, query: str, enable_reflection: Optional[bool] = None) -> List[MemoryEntry]:
        """
        Execute retrieval with planning.

        Note: ``enable_reflection`` is accepted for interface compatibility
        but is intentionally ignored.
        """
        # Reset before every question so parallel callers do not inherit
        # timing from an earlier query on the same worker thread.
        self._timing_local.judge_time = 0.0
        if self.enable_planning:
            return self._retrieve_with_planning(query, enable_reflection)
        return self._semantic_search(query)

    def _semantic_search(self, query: str) -> List[MemoryEntry]:
        """
        Semantic Layer Retrieval (Section 3.3)
        R_sem = Top-n(cos(E(q_sem), E(m_i)))
        """
        return self.vector_store.semantic_search(query, top_k=self.semantic_top_k)

    def _merge_and_deduplicate_entries(self, entries: List[MemoryEntry]) -> List[MemoryEntry]:
        """
        Merge and deduplicate memory entries by entry_id.
        """
        seen_ids: set = set()
        merged: List[MemoryEntry] = []

        for entry in entries:
            if entry.entry_id not in seen_ids:
                seen_ids.add(entry.entry_id)
                merged.append(entry)

        return merged

    def _parse_time_range(self, time_expression: str) -> Optional[tuple]:
        """
        Parse time expression to time range.

        Examples:
        - "last week" -> (last Monday 00:00, last Sunday 23:59)
        - "November 15" -> (2025-11-15 00:00, 2025-11-15 23:59)
        """
        try:
            parsed_date = dateparser.parse(
                time_expression,
                settings={"PREFER_DATES_FROM": "past"},
            )
            if parsed_date:
                start_time = parsed_date.replace(hour=0, minute=0, second=0)
                end_time = parsed_date.replace(hour=23, minute=59, second=59)
                if "week" in time_expression.lower() or "周" in time_expression:
                    start_time = start_time - timedelta(days=7)
                    end_time = end_time + timedelta(days=7)
                return (start_time.isoformat(), end_time.isoformat())
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _dedupe_preserve_order(items: List[str]) -> List[str]:
        """Order-preserving dedup; drops empties and non-strings."""
        seen: set = set()
        out: List[str] = []
        for it in items:
            if not isinstance(it, str):
                continue
            s = it.strip()
            if not s or s in seen:
                continue
            seen.add(s)
            out.append(s)
        return out

    @staticmethod
    def _extract_word_keywords(text: str, limit: int = 8) -> List[str]:
        """
        Extract a minimal list of word-level keywords from a free-form
        question for the BM25 layer. We deliberately keep it simple: split
        on non-word characters, drop very short / common stopwords, dedupe,
        and cap at `limit`. Used only when the LLM plan omits a keywords
        list; the BM25 layer already tokenizes internally.
        """
        if not text:
            return []
        stop = {
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "of",
            "in",
            "on",
            "at",
            "to",
            "for",
            "with",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "do",
            "does",
            "did",
            "have",
            "has",
            "had",
            "what",
            "when",
            "where",
            "who",
            "whom",
            "why",
            "how",
            "which",
            "this",
            "that",
            "these",
            "those",
            "i",
            "you",
            "he",
            "she",
            "it",
            "we",
            "they",
            "as",
            "by",
            "from",
            "if",
            "then",
            "than",
        }
        tokens = re.findall(r"[A-Za-z0-9]+", text)
        out: List[str] = []
        seen: set = set()
        for tok in tokens:
            low = tok.lower()
            if len(low) < 2 or low in stop:
                continue
            if low in seen:
                continue
            seen.add(low)
            out.append(tok)
            if len(out) >= limit:
                break
        return out

    # ------------------------------------------------------------------
    # Minimal judge (Tier 1/2/3)
    # ------------------------------------------------------------------

    def _format_contexts_for_check(self, contexts: List[MemoryEntry]) -> str:
        """
        Format contexts for adequacy checking (more concise than full format)
        """
        formatted = []
        for i, entry in enumerate(contexts, 1):
            parts = [f"[Info {i}] {entry.lossless_restatement}"]
            if entry.timestamp:
                parts.append(f"Time: {entry.timestamp}")
            formatted.append(" | ".join(parts))

        return "\n".join(formatted)

    def _format_contexts_for_check_full(self, contexts: List[MemoryEntry]) -> str:
        """
        Format contexts for adequacy checking (more concise than full format)
        """
        formatted = []
        for i, entry in enumerate(contexts, 1):
            parts = [f"[Context {i}]"]
            parts.append(f"Content: {entry.lossless_restatement}")

            if entry.timestamp:
                parts.append(f"Time: {entry.timestamp}")

            if entry.location:
                parts.append(f"Location: {entry.location}")

            if entry.persons:
                parts.append(f"Persons: {', '.join(entry.persons)}")

            if entry.entities:
                parts.append(f"Related Entities: {', '.join(entry.entities)}")

            if entry.topic:
                parts.append(f"Topic: {entry.topic}")

            formatted.append("\n".join(parts))

        return "\n\n".join(formatted)

    def _judge_minimal(
        self,
        query: str,
        results: List[MemoryEntry],
    ) -> bool:
        """
        Single LLM call: is the accumulated context sufficient to answer?
        Returns True for "complete", False otherwise (including parse errors).
        """
        if not results:
            return False

        judge_start = time.perf_counter()
        context_str = self._format_contexts_for_check(results)
        prompt = MINIMAL_JUDGE_PROMPT.format(
            query=query,
            result_count=len(results),
            context_str=context_str,
        )
        messages = [
            {
                "role": "system",
                "content": ("You are an information sufficiency evaluator. You must output valid JSON format."),
            },
            {"role": "user", "content": prompt},
        ]

        try:
            response_format = None
            if hasattr(self.config, "USE_JSON_FORMAT") and self.config.USE_JSON_FORMAT:
                response_format = {"type": "json_object"}

            judge_client = self.judge_llm_client
            response, usage = judge_client.chat_completion(messages, temperature=0.1, response_format=response_format)
            result = judge_client.extract_json(response)

            assessment = result.get("assessment", "incomplete") if isinstance(result, dict) else "incomplete"
            return assessment == "complete"

        except Exception:
            return False
        finally:
            elapsed = time.perf_counter() - judge_start
            current = getattr(self._timing_local, "judge_time", 0.0)
            self._timing_local.judge_time = current + elapsed

    # ------------------------------------------------------------------
    # Plan (Tier 3 lazy planning)
    # ------------------------------------------------------------------

    def _plan(self, query: str) -> Dict[str, Any]:
        """
        Single LLM call using PLAN_ONLY_PROMPT.

        Returns:
            {
                "required_info": List[str],
                "keywords": List[str],
                "persons": List[str],
                "locations": List[str],
                "time_expression": Optional[str],
                "entities": List[str],
            }
        On failure returns a fallback plan keyed only on the original query.
        """
        prompt = PLAN_ONLY_PROMPT.format(query=query)
        messages = [
            {
                "role": "system",
                "content": ("You are an intelligent retrieval planner. You must output valid JSON format."),
            },
            {"role": "user", "content": prompt},
        ]

        try:
            response_format = None
            if hasattr(self.config, "USE_JSON_FORMAT") and self.config.USE_JSON_FORMAT:
                response_format = {"type": "json_object"}

            # Use load-balanced LLM client if multi-instance mode is enabled
            llm_client = self._get_llm_client()
            response, usage = llm_client.chat_completion(
                messages, temperature=0.2, response_format=response_format, role="P1"
            )
            result = llm_client.extract_json(response)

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
                required_info = self._dedupe_preserve_order(required_info)
                if not required_info:
                    required_info = [query]
            result["required_info"] = required_info

            kw = result.get("keywords")
            if not isinstance(kw, list) or not kw:
                kw = self._extract_word_keywords(query) or [query]
            else:
                kw = self._dedupe_preserve_order(kw) or self._extract_word_keywords(query) or [query]
            result["keywords"] = kw

            result.setdefault("persons", [])
            result.setdefault("locations", [])
            result.setdefault("time_expression", None)
            result.setdefault("entities", [])

            return result

        except Exception:
            return {
                "required_info": [query],
                "keywords": self._extract_word_keywords(query) or [query],
                "persons": [],
                "locations": [],
                "time_expression": None,
                "entities": [],
            }

    # ------------------------------------------------------------------
    # Gap Plan (Tier 4 gap planning)
    # ------------------------------------------------------------------

    def _gap_plan(
        self,
        query: str,
        required_info: List[str],
        searched_required_info: List[str],
        current_results: List[MemoryEntry],
    ) -> List[str]:
        """
        Identify missing information after Tier 3 retrieval.

        Uses GAP_PLAN_PROMPT_V2 to determine which required_info items are
        still unsupported by the retrieved memory.

        Returns a list of missing_information strings.
        Fallback: returns required_info (re-search everything).
        keywords / persons / locations / time_expression / entities are
        reused from the Tier 3 _plan result by the caller.
        """
        if not required_info:
            return []
        context_str = self._format_contexts_for_check(current_results)
        prompt = GAP_PLAN_PROMPT.format(
            query=query,
            required_info=json.dumps(required_info, ensure_ascii=False),
            searched_required_info=json.dumps(searched_required_info, ensure_ascii=False),
            result_count=len(current_results),
            context_str=context_str,
        )
        messages = [
            {
                "role": "system",
                "content": ("You are a retrieval gap planner. You must output valid JSON format."),
            },
            {"role": "user", "content": prompt},
        ]

        try:
            response_format = None
            if hasattr(self.config, "USE_JSON_FORMAT") and self.config.USE_JSON_FORMAT:
                response_format = {"type": "json_object"}

            # Use load-balanced LLM client if multi-instance mode is enabled
            llm_client = self._get_llm_client()
            response, usage = llm_client.chat_completion(
                messages, temperature=0.2, response_format=response_format, role="R1"
            )
            result = llm_client.extract_json(response)

            if isinstance(result, list):
                if not result:
                    raise ValueError("Empty list from LLM output")
                result = result[0]
            if not isinstance(result, dict):
                raise ValueError(f"Expected dict, got {type(result)}: {result}")

            missing = result.get("missing_information")
            if not isinstance(missing, list):
                return required_info
            missing = self._dedupe_preserve_order(missing)

            return missing if missing else []

        except Exception:
            return []

    # ------------------------------------------------------------------
    # Tier 3 layer execution (returns three lists, not merged)
    # ------------------------------------------------------------------

    def _run_standard_layer(
        self,
        semantic_queries: List[str],
        keywords: List[str],
        persons: List[str],
        locations: List[str],
        time_expression: Optional[str],
        entities: List[str],
        semantic_k: Optional[int] = None,
        layer_label: str = "Tier3",
        threshold: float = 0.0,
        skip_semantic: bool = False,
        keyword_top_k: Optional[int] = None,
        structured_top_k: Optional[int] = None,
    ) -> Tuple[List[MemoryEntry], List[MemoryEntry], List[MemoryEntry]]:
        """
        Execute parallel semantic / keyword / structured retrieval.

        Args:
            semantic_queries: queries for semantic search layer.
            semantic_k: top_k for semantic layer. Defaults to self.TIER3_K.
            layer_label: log prefix ("Tier3" or "Tier4-Ext").
            skip_semantic: skip semantic layer (e.g. Tier3 after plan fallback).
        """
        sem_k = semantic_k if semantic_k is not None else self.TIER3_K
        kw_k = keyword_top_k if keyword_top_k is not None else self.keyword_top_k
        struct_k = structured_top_k if structured_top_k is not None else self.structured_top_k

        targeted_queries = self._dedupe_preserve_order(semantic_queries)
        if not targeted_queries and not skip_semantic:
            return [], [], []
        keywords = (
            self._dedupe_preserve_order(keywords)
            or self._extract_word_keywords(" ".join(semantic_queries))
            or [targeted_queries[0]]
        )
        persons = self._dedupe_preserve_order(persons or [])
        location = locations[0] if locations else None
        entities = self._dedupe_preserve_order(entities or [])

        timestamp_range = None
        if time_expression:
            timestamp_range = self._parse_time_range(time_expression)
        has_structured = any([persons, location, entities, timestamp_range])

        sem_with_scores: List[tuple] = []
        kw_results: List[MemoryEntry] = []
        st_results: List[MemoryEntry] = []

        futures_map: Dict = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_retrieval_workers) as executor:
            if not skip_semantic:
                for q in targeted_queries:
                    f = executor.submit(
                        self.vector_store.semantic_search_with_scores,
                        q,
                        sem_k,
                        threshold,
                    )
                    futures_map[f] = ("semantic", q)

            kw_f = executor.submit(self.vector_store.keyword_search, keywords, kw_k)
            futures_map[kw_f] = ("keyword", None)

            if has_structured:
                st_f = executor.submit(
                    self.vector_store.structured_search,
                    persons if persons else None,
                    timestamp_range,
                    location,
                    entities if entities else None,
                    struct_k,
                )
                futures_map[st_f] = ("structured", None)

            for future in concurrent.futures.as_completed(futures_map):
                layer, info = futures_map[future]
                try:
                    res = future.result()
                    if layer == "semantic":
                        sem_with_scores.extend(res)
                    elif layer == "keyword":
                        kw_results = res
                    else:
                        st_results = res
                except Exception as exc:
                    print(f"[{layer_label}] {layer} retrieval failed: {exc}")

        sem_entries = [entry for entry, _ in sem_with_scores]
        return sem_entries, kw_results, st_results

    def _run_extended_layer(
        self,
        semantic_queries: List[str],
        keywords: List[str],
        persons: List[str],
        locations: List[str],
        time_expression: Optional[str],
        entities: List[str],
        threshold: float,
    ) -> Tuple[List[MemoryEntry], List[MemoryEntry], List[MemoryEntry]]:
        """
        Re-execute ALL three retrieval layers at Tier-4 extended depth.

        Uses Tier-4 keyword and structured depths without mutating shared
        retriever configuration.
        """
        return self._run_standard_layer(
            semantic_queries,
            keywords,
            persons,
            locations,
            time_expression,
            entities,
            semantic_k=self.TIER4_K,
            layer_label="Tier4-Ext",
            threshold=threshold,
            keyword_top_k=self.TIER4_KW_K,
            structured_top_k=self.TIER4_STRUCT_K,
        )

    def _run_tier5_layer(
        self,
        semantic_queries: List[str],
        keywords: List[str],
        persons: List[str],
        locations: List[str],
        time_expression: Optional[str],
        entities: List[str],
        threshold: float,
    ) -> Tuple[List[MemoryEntry], List[MemoryEntry], List[MemoryEntry]]:
        """
        Re-execute ALL three retrieval layers at Tier-5 depth
        (sem k=75, kw/struct k=50) without mutating shared configuration.
        """
        return self._run_standard_layer(
            semantic_queries,
            keywords,
            persons,
            locations,
            time_expression,
            entities,
            semantic_k=self.TIER5_K,
            layer_label="Tier5",
            threshold=threshold,
            keyword_top_k=50,
            structured_top_k=50,
        )

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def _retrieve_with_planning(
        self,
        query: str,
        enable_reflection: Optional[bool] = None,
    ) -> List[MemoryEntry]:
        """
        5-Tier + FALLBACK escalation retrieval.

        Tier 1: semantic(k=5) → merge → Judge → TIER1 return
        Tier 2: semantic(k=25) → merge → Judge → TIER2 return
        Tier 3: Planner → required_info → 3-layer → Judge → TIER3 return
        Tier 4: Gap Planner → missing_information → 3-layer → Judge → TIER4 return
        Tier 5: Gap Planner → missing_information → 3-layer (sem k=75, kw/struct k=50) → Judge → TIER5 return
        FALLBACK: return accumulated, last_status="fallback"
        """
        self.last_status = "ok"
        self.last_tier = ""
        self._active_tier = None
        threshold = getattr(self.config, "SEMANTIC_PRUNE_THRESHOLD", 0.0)

        accumulated: List[MemoryEntry] = []
        searched_required_info: List[str] = []

        # ---------- Tier 1: semantic top-5 ----------
        t1_s = time.time()
        try:
            res1 = self.vector_store.semantic_search_with_scores(query, top_k=self.TIER1_K)
        except Exception:
            res1 = []
        t1_search = time.time() - t1_s
        accumulated = self._merge_and_deduplicate_entries(accumulated + [e for e, _ in res1])
        self._active_tier = "TIER1"
        t1_j_s = time.time()
        t1_judge = self._judge_minimal(query, accumulated) if accumulated else False
        t1_judge_t = time.time() - t1_j_s
        if accumulated and t1_judge:
            self.last_tier = "TIER1"
            self.last_timing = {"tier1_search": t1_search, "tier1_judge": t1_judge_t}
            return accumulated

        if self.max_tier <= 1:
            self.last_tier = "TIER1"
            self.last_status = "fallback"
            self.last_timing = {"tier1_search": t1_search, "tier1_judge": t1_judge_t}
            return accumulated

        # ---------- Tier 2: semantic top-25 ----------
        t2_s = time.time()
        try:
            res2 = self.vector_store.semantic_search_with_scores(query, top_k=self.TIER2_K)
        except Exception:
            res2 = []
        t2_search = time.time() - t2_s
        accumulated = self._merge_and_deduplicate_entries(accumulated + [e for e, _ in res2])
        self._active_tier = "TIER2"
        t2_j_s = time.time()
        t2_judge = self._judge_minimal(query, accumulated) if accumulated else False
        t2_judge_t = time.time() - t2_j_s
        if accumulated and t2_judge:
            self.last_tier = "TIER2"
            self.last_timing = {
                "tier1_search": t1_search,
                "tier1_judge": t1_judge_t,
                "tier2_search": t2_search,
                "tier2_judge": t2_judge_t,
            }
            return accumulated

        if self.max_tier <= 2:
            self.last_tier = "TIER2"
            self.last_status = "fallback"
            self.last_timing = {
                "tier1_search": t1_search,
                "tier1_judge": t1_judge_t,
                "tier2_search": t2_search,
                "tier2_judge": t2_judge_t,
            }
            return accumulated

        # ---------- Tier 3: Planner → required_info → 3-layer ----------
        t3_p_s = time.time()
        plan = self._plan(query)
        t3_plan = time.time() - t3_p_s
        searched_required_info += plan["required_info"]
        semantic_queries = plan["required_info"][:4]
        plan_fallback = semantic_queries == [query]
        t3_r_s = time.time()
        sem3, kw3, st3 = self._run_standard_layer(
            semantic_queries,
            plan["keywords"],
            plan["persons"],
            plan["locations"],
            plan["time_expression"],
            plan["entities"],
            semantic_k=self.TIER3_K,
            layer_label="Tier3",
            threshold=threshold,
            skip_semantic=plan_fallback,
        )
        t3_retrieval = time.time() - t3_r_s
        accumulated = self._merge_and_deduplicate_entries(accumulated + sem3 + kw3 + st3)
        self._active_tier = "TIER3"
        t3_j_s = time.time()
        t3_judge = self._judge_minimal(query, accumulated) if accumulated else False
        t3_judge_t = time.time() - t3_j_s
        if accumulated and t3_judge:
            self.last_tier = "TIER3"
            self.last_timing = {
                "tier1_search": t1_search,
                "tier1_judge": t1_judge_t,
                "tier2_search": t2_search,
                "tier2_judge": t2_judge_t,
                "tier3_plan": t3_plan,
                "tier3_retrieval": t3_retrieval,
                "tier3_judge": t3_judge_t,
            }
            return accumulated

        if self.max_tier <= 3:
            self.last_tier = "TIER3"
            self.last_status = "fallback"
            self.last_timing = {
                "tier1_search": t1_search,
                "tier1_judge": t1_judge_t,
                "tier2_search": t2_search,
                "tier2_judge": t2_judge_t,
                "tier3_plan": t3_plan,
                "tier3_retrieval": t3_retrieval,
                "tier3_judge": t3_judge_t,
            }
            return accumulated

        # ---------- Tier 4: Gap Planner → missing_information → 3-layer ----------
        t4_p_s = time.time()
        missing = self._gap_plan(query, plan["required_info"], searched_required_info, accumulated)
        t4_gap = time.time() - t4_p_s
        if not missing:
            self.last_tier = "FALLBACK"
            self.last_status = "fallback"
            self.last_timing = {
                "tier1_search": t1_search,
                "tier1_judge": t1_judge_t,
                "tier2_search": t2_search,
                "tier2_judge": t2_judge_t,
                "tier3_plan": t3_plan,
                "tier3_retrieval": t3_retrieval,
                "tier3_judge": t3_judge_t,
                "tier4_gap": t4_gap,
            }
            return accumulated
        searched_required_info += missing
        t4_r_s = time.time()
        sem4, kw4, st4 = self._run_extended_layer(
            missing,
            plan["keywords"],
            plan["persons"],
            plan["locations"],
            plan["time_expression"],
            plan["entities"],
            threshold=threshold,
        )
        t4_retrieval = time.time() - t4_r_s
        accumulated = self._merge_and_deduplicate_entries(accumulated + sem4 + kw4 + st4)
        self._active_tier = "TIER4"
        t4_j_s = time.time()
        t4_judge = self._judge_minimal(query, accumulated) if accumulated else False
        t4_judge_t = time.time() - t4_j_s
        if accumulated and t4_judge:
            self.last_tier = "TIER4"
            self.last_timing = {
                "tier1_search": t1_search,
                "tier1_judge": t1_judge_t,
                "tier2_search": t2_search,
                "tier2_judge": t2_judge_t,
                "tier3_plan": t3_plan,
                "tier3_retrieval": t3_retrieval,
                "tier3_judge": t3_judge_t,
                "tier4_gap": t4_gap,
                "tier4_retrieval": t4_retrieval,
                "tier4_judge": t4_judge_t,
            }
            return accumulated

        if self.max_tier <= 4:
            self.last_tier = "TIER4"
            self.last_status = "fallback"
            self.last_timing = {
                "tier1_search": t1_search,
                "tier1_judge": t1_judge_t,
                "tier2_search": t2_search,
                "tier2_judge": t2_judge_t,
                "tier3_plan": t3_plan,
                "tier3_retrieval": t3_retrieval,
                "tier3_judge": t3_judge_t,
                "tier4_gap": t4_gap,
                "tier4_retrieval": t4_retrieval,
                "tier4_judge": t4_judge_t,
            }
            return accumulated

        # ---------- Tier 5: Gap Plan → 3-layer (sem k=75, kw/struct k=50) ----------
        t5_p_s = time.time()
        missing5 = self._gap_plan(query, plan["required_info"], searched_required_info, accumulated)
        t5_gap = time.time() - t5_p_s
        if not missing5:
            self.last_tier = "FALLBACK"
            self.last_status = "fallback"
            self.last_timing = {
                "tier1_search": t1_search,
                "tier1_judge": t1_judge_t,
                "tier2_search": t2_search,
                "tier2_judge": t2_judge_t,
                "tier3_plan": t3_plan,
                "tier3_retrieval": t3_retrieval,
                "tier3_judge": t3_judge_t,
                "tier4_gap": t4_gap,
                "tier4_retrieval": t4_retrieval,
                "tier4_judge": t4_judge_t,
                "tier5_gap": t5_gap,
            }
            return accumulated
        searched_required_info += missing5
        t5_r_s = time.time()
        sem5, kw5, st5 = self._run_tier5_layer(
            missing5,
            plan["keywords"],
            plan["persons"],
            plan["locations"],
            plan["time_expression"],
            plan["entities"],
            threshold=threshold,
        )
        t5_retrieval = time.time() - t5_r_s
        accumulated = self._merge_and_deduplicate_entries(accumulated + sem5 + kw5 + st5)
        self._active_tier = "TIER5"
        t5_j_s = time.time()
        t5_judge = self._judge_minimal(query, accumulated) if accumulated else False
        t5_judge_t = time.time() - t5_j_s
        if accumulated and t5_judge:
            self.last_tier = "TIER5"
            self.last_timing = {
                "tier1_search": t1_search,
                "tier1_judge": t1_judge_t,
                "tier2_search": t2_search,
                "tier2_judge": t2_judge_t,
                "tier3_plan": t3_plan,
                "tier3_retrieval": t3_retrieval,
                "tier3_judge": t3_judge_t,
                "tier4_gap": t4_gap,
                "tier4_retrieval": t4_retrieval,
                "tier4_judge": t4_judge_t,
                "tier5_gap": t5_gap,
                "tier5_retrieval": t5_retrieval,
                "tier5_judge": t5_judge_t,
            }
            return accumulated

        # ---------- FALLBACK ----------
        self.last_tier = "FALLBACK"
        self.last_status = "fallback"
        self.last_timing = {
            "tier1_search": t1_search,
            "tier1_judge": t1_judge_t,
            "tier2_search": t2_search,
            "tier2_judge": t2_judge_t,
            "tier3_plan": t3_plan,
            "tier3_retrieval": t3_retrieval,
            "tier3_judge": t3_judge_t,
            "tier4_gap": t4_gap,
            "tier4_retrieval": t4_retrieval,
            "tier4_judge": t4_judge_t,
            "tier5_gap": t5_gap,
            "tier5_retrieval": t5_retrieval,
            "tier5_judge": t5_judge_t,
        }
        return accumulated

    # ------------------------------------------------------------------
    # Tier-level F1 bookkeeping
    # ------------------------------------------------------------------

    def record_f1(self, f1: float, query: Optional[str] = None) -> None:
        """
        Record an F1 score for the most recent retrieval call.

        Reads ``self.last_tier`` (set inside ``_retrieve_with_planning``)
        and appends ``f1`` to the corresponding bucket.  Also appends a
        history entry capturing tier / route / status / f1 so the final
        tier used per query is persisted across the whole run.

        If ``last_tier`` is empty / unknown (e.g. ``record_f1`` is called
        before any retrieval, or the retriever is some other version), the
        call is a no-op with a stderr-style print.

        Concurrency caveat: ``last_tier`` is a single mutable instance
        attribute.  When the retriever is shared across worker threads
        (e.g. ``test_locomo10.py --parallel-questions``) individual queries
        may be mis-bucketed because another thread may have overwritten
        ``last_tier`` between ``retrieve()`` and ``record_f1()``.  Aggregate
        per-tier means remain meaningful but per-query attribution is not
        guaranteed in concurrent mode.  Use sequential mode (the default)
        when exact attribution matters.
        """
        tier = self.last_tier or ""
        if tier not in self.tier_f1_buckets:
            return
        try:
            f1_val = float(f1)
        except (TypeError, ValueError):
            return
        with self._stats_lock:
            self.tier_f1_buckets[tier].append(f1_val)
            self.tier_history.append(
                {
                    "query": query,
                    "tier": tier,
                    "status": self.last_status,
                    "f1": f1_val,
                }
            )

    def get_tier_stats(self) -> Dict[str, Any]:
        """
        Compute per-tier F1 averages plus a tier distribution and overall
        mean.  Empty buckets report ``count=0, mean_f1=0.0``.
        """
        per_tier: Dict[str, Dict[str, float]] = {}
        all_values: List[float] = []
        distribution: Dict[str, int] = {}
        for name in self.TIER_NAMES:
            values = self.tier_f1_buckets.get(name, [])
            distribution[name] = len(values)
            if values:
                per_tier[name] = {
                    "count": len(values),
                    "mean_f1": sum(values) / len(values),
                    "min": min(values),
                    "max": max(values),
                }
                all_values.extend(values)
            else:
                per_tier[name] = {
                    "count": 0,
                    "mean_f1": 0.0,
                    "min": 0.0,
                    "max": 0.0,
                }
        overall = {
            "count": len(all_values),
            "mean_f1": (sum(all_values) / len(all_values)) if all_values else 0.0,
        }
        return {
            "per_tier": per_tier,
            "overall": overall,
            "tier_distribution": distribution,
        }

    def save_tier_stats(self, path: str) -> None:
        """Write ``{history, stats}`` JSON to ``path`` (creates parents)."""
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        payload = {
            "history": self.tier_history,
            "stats": self.get_tier_stats(),
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def reset_tier_stats(self) -> None:
        """Clear all per-tier F1 buckets and the tier history."""
        self.tier_history = []
        self.tier_f1_buckets = {name: [] for name in self.TIER_NAMES}
