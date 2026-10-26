# Modified from https://github.com/aiming-lab/SimpleMem
"""
LocalMem - Efficient Lifelong Memory for LLM Agents
Main system class integrating all components
"""

import asyncio
from typing import List, Optional

from core.answer_generator import AnswerGenerator
from core.tier_retriever import TierRetriever
from database.vector_store import VectorStore
from models.memory_entry import MemoryEntry
from utils.embedding import EmbeddingModel, EmbeddingSyncAPIClient
from utils.llm_client import LLMClient


class LocalMemSystem:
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
        enable_parallel_retrieval: Optional[bool] = None,
        max_retrieval_workers: Optional[int] = None,
        embedding_api_base_url: str = None,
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
        """
        print("=" * 60)
        print("Initializing LocalMem System")
        print("=" * 60)

        # Initialize core components
        self.llm_client = LLMClient(
            config=config,
            api_key=api_key,
            model=model,
            base_url=base_url,
            enable_thinking=enable_thinking,
            use_streaming=use_streaming,
        )
        if embedding_api_base_url:
            # VectorStore is synchronous. Rollout code runs its store calls in
            # worker threads, so use a synchronous HTTP client here instead of
            # crossing event loops with an AsyncClient.
            self.embedding_model = EmbeddingSyncAPIClient(
                config=config,
                base_url=embedding_api_base_url,
                api_key=getattr(config, "EMBEDDING_API_KEY", None) or None,
            )
        else:
            self.embedding_model = EmbeddingModel(config=config)

        if db_path is None:
            db_path = config.LANCEDB_PATH

        self.vector_store = VectorStore(
            config=config, db_path=db_path, embedding_model=self.embedding_model, table_name=table_name
        )

        if clear_db:
            print("\nClearing existing database...")
            self.vector_store.clear()

        self.hybrid_retriever = TierRetriever(
            config=config,
            llm_client=self.llm_client,
            vector_store=self.vector_store,
            judge_llm_client=self.llm_client,
            enable_parallel_retrieval=enable_parallel_retrieval,
            max_retrieval_workers=max_retrieval_workers,
        )

        self.answer_generator = AnswerGenerator(config=config, llm_client=self.llm_client)

        print("\nSystem initialization complete!")
        print("=" * 60)

    async def ask(self, question: str, route_action: Optional[dict] = None) -> str:
        """
        Ask question - Core Q&A interface

        Args:
        - question: User question
        - route_action: Optional dict {"path": "...", "k": ...} from router policy.

        Returns:
        - Answer
        """
        if route_action is not None and isinstance(route_action, dict) and route_action:
            raise ValueError("route_action is not supported by this LocalMemSystem implementation")

        contexts = await asyncio.to_thread(self.hybrid_retriever.retrieve, question)
        answer = await asyncio.to_thread(self.answer_generator.generate_answer, question, contexts)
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
