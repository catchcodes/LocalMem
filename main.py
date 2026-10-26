# Modified from https://github.com/aiming-lab/SimpleMem
"""
LocalMem - Efficient Lifelong Memory for LLM Agents
Main system class integrating all components
"""

from typing import List, Optional

from core.answer_generator import AnswerGenerator
from core.hybrid_retriever import HybridRetriever
from core.memory_builder import MemoryBuilder
from database.vector_store import VectorStore
from models.memory_entry import Dialogue, MemoryEntry
from utils.embedding import EmbeddingModel
from utils.llm_client import LLMClient


class LocalMemSystem:
    """
    LocalMem Main System

    Three-stage pipeline:
    1. Semantic Structured Compression (Section 3.1): add_dialogue() -> MemoryBuilder -> VectorStore
    2. Online Semantic Synthesis (Section 3.2): Intra-session consolidation during write
    3. Intent-Aware Retrieval Planning (Section 3.3): ask() -> HybridRetriever -> AnswerGenerator
    """

    def __init__(
        self,
        config,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        db_path: Optional[str] = None,
        table_name: Optional[str] = None,
        clear_db: bool = False,
        enable_thinking: Optional[bool] = None,
        use_streaming: Optional[bool] = None,
        enable_planning: Optional[bool] = None,
        enable_reflection: Optional[bool] = None,
        max_reflection_rounds: Optional[int] = None,
        enable_parallel_processing: Optional[bool] = None,
        max_parallel_workers: Optional[int] = None,
        enable_parallel_retrieval: Optional[bool] = None,
        max_retrieval_workers: Optional[int] = None,
        route_mode: Optional[str] = None,
        embedding_model: Optional[EmbeddingModel] = None,
    ):
        """
        Initialize system

        Args:
        - api_key: OpenAI API key
        - model: LLM model name
        - base_url: Custom OpenAI base URL (for compatible APIs)
        - db_path: Database path
        - table_name: Memory table name (for parallel processing)
        - clear_db: Whether to clear existing database
        - enable_thinking: Enable deep thinking mode (for Qwen and compatible models)
        - use_streaming: Enable streaming responses
        - enable_planning: Enable multi-query planning for retrieval (None=use config default)
        - enable_reflection: Enable reflection-based additional retrieval (None=use config default)
        - max_reflection_rounds: Maximum number of reflection rounds (None=use config default)
        - enable_parallel_processing: Enable parallel processing for memory building (None=use config default)
        - max_parallel_workers: Maximum number of parallel workers for memory building (None=use config default)
        - enable_parallel_retrieval: Enable parallel processing for retrieval queries (None=use config default)
        - max_retrieval_workers: Maximum number of parallel workers for retrieval (None=use config default)
        - embedding_model: Reuse an already-loaded EmbeddingModel instead of loading a
          fresh one from disk/GPU. Callers that spin up many short-lived
          LocalMemSystem instances (e.g. one per test sample/entry with its own
          LanceDB directory) should create a single EmbeddingModel up front and
          pass it in here to avoid repeatedly reloading the same model weights.
          Encoding is purely a forward pass through fixed weights, so sharing
          the instance does not change any embedding/retrieval/answer output.
        """
        print("=" * 60)
        print("Initializing LocalMem System")
        print("=" * 60)

        print(f"Answer Client: model={model}, base_url={base_url}")
        self.llm_client = LLMClient(
            config=config,
            api_key=api_key,
            model=model,
            base_url=base_url,
            enable_thinking=enable_thinking,
            use_streaming=use_streaming,
        )

        self.embedding_model = embedding_model or EmbeddingModel(config=config)
        self.vector_store = VectorStore(
            config=config,
            db_path=db_path,
            embedding_model=self.embedding_model,
            table_name=table_name,
        )

        if clear_db:
            print("\nClearing existing database...")
            self.vector_store.clear()

        # Initialize three major modules
        self.memory_builder_llm_client = LLMClient(
            config=config,
            base_url=config.MEMORY_BUILDER_BASE_URL,
            enable_thinking=enable_thinking,
            use_streaming=use_streaming,
        )

        self.memory_builder = MemoryBuilder(
            config=config,
            llm_client=self.memory_builder_llm_client,
            vector_store=self.vector_store,
            enable_parallel_processing=enable_parallel_processing,
            max_parallel_workers=max_parallel_workers,
        )

        self.retrieval_llm_client = LLMClient(
            config=config,
            base_url=config.RETRIEVAL_BASE_URL,
            enable_thinking=enable_thinking,
            use_streaming=use_streaming,
        )

        route_mode = (route_mode or getattr(config, "ROUTE_MODE", "standard")).strip().lower()
        if route_mode not in {"standard", "tier"}:
            raise ValueError(f"Unsupported route_mode={route_mode!r}; expected 'standard' or 'tier'")
        if route_mode == "tier":
            from core.tier_retriever import TierRetriever

            print(f"Retriever Judge Client: model={model}, base_url={config.RETRIEVAL_JUDGE_BASE_URL}")
            self.judge_llm_client = LLMClient(
                config=config,
                api_key=api_key or getattr(config, "JUDGE_API_KEY", None),
                model=model,
                base_url=config.RETRIEVAL_JUDGE_BASE_URL,
                enable_thinking=enable_thinking,
                use_streaming=use_streaming,
            )

            self.hybrid_retriever = TierRetriever(
                config=config,
                llm_client=self.retrieval_llm_client,
                judge_llm_client=self.judge_llm_client,
                vector_store=self.vector_store,
                enable_parallel_retrieval=enable_parallel_retrieval,
                max_retrieval_workers=max_retrieval_workers,
                max_tier=getattr(config, "MAX_TIER", None),
            )
            print("  Retriever: TierRetriever (route_mode=tier)")
        else:
            self.hybrid_retriever = HybridRetriever(
                config=config,
                llm_client=self.retrieval_llm_client,
                vector_store=self.vector_store,
                enable_planning=enable_planning,
                enable_reflection=enable_reflection,
                max_reflection_rounds=max_reflection_rounds,
                enable_parallel_retrieval=enable_parallel_retrieval,
                max_retrieval_workers=max_retrieval_workers,
            )
            print("  Retriever: HybridRetriever (route_mode=standard)")

        self.answer_generator = AnswerGenerator(config=config, llm_client=self.llm_client)

        print("\nSystem initialization complete!")
        print("=" * 60)

    def add_dialogue(self, speaker: str, content: str, timestamp: Optional[str] = None):
        """
        Add a single dialogue

        Args:
        - speaker: Speaker name
        - content: Dialogue content
        - timestamp: Timestamp (ISO 8601 format)
        """
        dialogue_id = self.memory_builder.next_dialogue_id
        self.memory_builder.next_dialogue_id += 1
        dialogue = Dialogue(
            dialogue_id=dialogue_id,
            speaker=speaker,
            content=content,
            timestamp=timestamp,
        )
        self.memory_builder.add_dialogue(dialogue)

    def add_dialogues(self, sample_idx: int, dialogues: List[Dialogue]):
        """
        Batch add dialogues

        Args:
        - dialogues: List of dialogues
        """
        self.memory_builder.add_dialogues(sample_idx, dialogues)

    def finalize(self):
        """
        Finalize dialogue input, process any remaining buffer (safety check)
        Note: In parallel mode, remaining dialogues are already processed
        """
        self.memory_builder.process_remaining()

    def reset_for_new_conversation(self):
        """
        Reset per-conversation state so a single LocalMemSystem instance can be
        reused across independent conversations/samples without leaking memory
        builder state (dialogue_buffer, previous_entries, processed_count).

        Typically paired with self.vector_store.clear() when running multiple
        samples in full-pipeline mode.
        """
        self.memory_builder.reset()

    def ask(self, question: str) -> str:
        """
        Ask question - Core Q&A interface

        Args:
        - question: User question

        Returns:
        - Answer
        """
        # Stage 3: Intent-Aware Retrieval Planning
        contexts = self.hybrid_retriever.retrieve(question)

        # Optional retriever extension hooks (not implemented by
        # HybridRetriever/TierRetriever themselves, but honored when present):
        #   * `last_answer` - a retriever variant that runs the judge/answer
        #     internally can expose the final answer and skip AnswerGenerator.
        #   * `last_route == "SKIP"` - signals that no context was needed and
        #     the answer LLM may reply from its own knowledge.
        last_answer = getattr(self.hybrid_retriever, "last_answer", None)
        if last_answer is not None:
            return last_answer

        allow_no_context = hasattr(self.hybrid_retriever, "last_route") and self.hybrid_retriever.last_route == "SKIP"

        # Generate answer from retrieved context C_q
        answer = self.answer_generator.generate_answer(question, contexts, allow_no_context=allow_no_context)

        return answer

    def get_all_memories(self) -> List[MemoryEntry]:
        """
        Get all memory entries (for debugging)
        """
        return self.vector_store.get_all_entries()

    def print_memories(self):
        """
        Print all memory entries (for debugging)
        """
        memories = self.get_all_memories()
        print("\n" + "=" * 60)
        print(f"All Memory Entries ({len(memories)} total)")
        print("=" * 60)

        for i, memory in enumerate(memories, 1):
            print(f"\n[Entry {i}]")
            print(f"ID: {memory.entry_id}")
            print(f"Restatement: {memory.lossless_restatement}")
            if memory.timestamp:
                print(f"Time: {memory.timestamp}")
            if memory.location:
                print(f"Location: {memory.location}")
            if memory.persons:
                print(f"Persons: {', '.join(memory.persons)}")
            if memory.entities:
                print(f"Entities: {', '.join(memory.entities)}")
            if memory.topic:
                print(f"Topic: {memory.topic}")
            print(f"Keywords: {', '.join(memory.keywords)}")

        print("\n" + "=" * 60)
