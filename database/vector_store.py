"""
Vector Store - Multi-View Indexing (Section 3.1)

Implements three-layer indexing I(m_k):
- Semantic Layer: s_k = E_dense(m_k) - Dense vector similarity
- Lexical Layer: l_k = E_sparse(m_k) - BM25 keyword matching (Tantivy FTS)
- Symbolic Layer: r_k = E_sym(m_k) - Metadata filtering (SQL)
"""

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import lancedb
import pyarrow as pa

from models.memory_entry import MemoryEntry
from utils.embedding import EmbeddingModel


def _sql_escape(value: Any) -> str:
    """Escape a string literal for LanceDB's SQL-like predicate API."""
    return str(value).replace("\\", "\\\\").replace("'", "''")


def _list_table_names(db: Any) -> List[str]:
    """Return table names across LanceDB versions.

    ``list_tables()`` was removed in recent LanceDB releases; ``table_names()``
    is the current API. Handle both, and the ``TableList`` wrapper some
    versions returned.
    """
    if hasattr(db, "table_names"):
        return list(db.table_names())
    tables = db.list_tables()
    if hasattr(tables, "tables"):
        tables = tables.tables
    return [t.name if hasattr(t, "name") else t for t in tables]


class VectorStore:
    """
    Multi-View Indexing - Storage and retrieval for memory units (Section 3.1)

    Three-layer indexing I(m_k):
    1. Semantic Layer: Dense embeddings for conceptual similarity
    2. Lexical Layer: Tantivy FTS for exact keyword matching
    3. Symbolic Layer: SQL-based metadata filtering
    """

    def __init__(
        self,
        config,
        db_path: str = None,
        embedding_model: EmbeddingModel = None,
        table_name: str = None,
        storage_options: Optional[Dict[str, Any]] = None,
    ):
        self.db_path = db_path or config.LANCEDB_PATH
        self.embedding_model = embedding_model or EmbeddingModel(config=config)
        self.table_name = table_name or config.MEMORY_TABLE_NAME
        self.table = None
        self._fts_initialized = False

        # Detect if using cloud storage (GCS, S3, Azure)
        self._is_cloud_storage = self.db_path.startswith(("gs://", "s3://", "az://"))

        # Connect to database
        if self._is_cloud_storage:
            self.db = lancedb.connect(self.db_path, storage_options=storage_options)
        else:
            os.makedirs(self.db_path, exist_ok=True)
            self.db = lancedb.connect(self.db_path)

        self._init_table()

    def _init_table(self):
        """Initialize table schema and FTS index."""
        schema = pa.schema(
            [
                pa.field("entry_id", pa.string()),
                pa.field("lossless_restatement", pa.string()),
                pa.field("keywords", pa.list_(pa.string())),
                pa.field("timestamp", pa.string()),
                pa.field("location", pa.string()),
                pa.field("persons", pa.list_(pa.string())),
                pa.field("entities", pa.list_(pa.string())),
                pa.field("topic", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), self.embedding_model.dimension)),
            ]
        )

        if self.table_name not in _list_table_names(self.db):
            self.table = self.db.create_table(self.table_name, schema=schema, exist_ok=True)
            print(f"Created new table: {self.table_name}")
        else:
            self.table = self.db.open_table(self.table_name)
            print(f"Opened existing table: {self.table_name}")

    def _init_fts_index(self):
        """Initialize Full-Text Search index on lossless_restatement column."""
        if self._fts_initialized:
            return

        try:
            # LanceDB removed the legacy Tantivy-backed FTS engine (use_tantivy=True
            # now raises "Tantivy-based FTS has been removed"); the native FTS engine
            # works for both local and cloud-backed tables, so always use it.
            self.table.create_fts_index(
                "lossless_restatement",
                use_tantivy=False,
                stem=True,
                replace=True,
            )
            print(f"FTS index created (native mode{', cloud storage' if self._is_cloud_storage else ''})")
            self._fts_initialized = True
        except Exception as e:
            print(f"FTS index creation skipped: {e}")

    def _results_to_entries(self, results: List[dict]) -> List[MemoryEntry]:
        """Convert LanceDB results to MemoryEntry objects."""
        entries = []
        for r in results:
            try:
                entries.append(
                    MemoryEntry(
                        entry_id=r["entry_id"],
                        lossless_restatement=r["lossless_restatement"],
                        keywords=list(r.get("keywords") or []),
                        timestamp=r.get("timestamp") or None,
                        location=r.get("location") or None,
                        persons=list(r.get("persons") or []),
                        entities=list(r.get("entities") or []),
                        topic=r.get("topic") or None,
                    )
                )
            except Exception as e:
                print(f"Warning: Failed to parse result: {e}")
                continue
        return entries

    def add_entries(self, entries: List[MemoryEntry]):
        """Batch add memory entries."""
        if not entries:
            return

        restatements = [entry.lossless_restatement for entry in entries]
        vectors = self.embedding_model.encode_documents(restatements)

        data = []
        for entry, vector in zip(entries, vectors):
            data.append(
                {
                    "entry_id": entry.entry_id,
                    "lossless_restatement": entry.lossless_restatement,
                    "keywords": entry.keywords,
                    "timestamp": entry.timestamp or "",
                    "location": entry.location or "",
                    "persons": entry.persons,
                    "entities": entry.entities,
                    "topic": entry.topic or "",
                    "vector": vector.tolist(),
                }
            )

        self.table.add(data)
        print(f"Added {len(entries)} memory entries")

        # Initialize FTS index after first data insertion
        if not self._fts_initialized:
            self._init_fts_index()

    def semantic_search(self, query: str, top_k: int = 5) -> List[MemoryEntry]:
        """
        Semantic Layer Search - Dense vector similarity (Section 3.1)
        s_k = E_dense(m_k)
        """
        try:
            if self.table.count_rows() == 0:
                return []

            query_vector = self.embedding_model.encode_single(query, is_query=True)
            results = self.table.search(query_vector.tolist()).limit(top_k).to_list()
            return self._results_to_entries(results)

        except Exception as e:
            print(f"Error during semantic search: {e}")
            return []

    def semantic_search_with_scores(
        self, query: str, top_k: int = 5, min_similarity: float = 0.0
    ) -> List[Tuple[MemoryEntry, float]]:
        """
        Semantic search returning entries with cosine similarity scores.

        LanceDB uses L2 distance by default. Since embeddings are L2-normalized
        (normalize_embeddings=True in EmbeddingModel), the relationship is:
            cosine_similarity = 1 - l2_distance^2 / 2

        Returns:
            List of (MemoryEntry, cosine_similarity) tuples, sorted by
            similarity descending.
        """
        try:
            if self.table.count_rows() == 0:
                return []

            query_vector = self.embedding_model.encode_single(query, is_query=True)
            results = self.table.search(query_vector.tolist()).limit(top_k).to_list()

            entries_with_scores = []
            for r in results:
                try:
                    l2_distance = r.get("_distance", 1.0)
                    cosine_similarity = max(0.0, 1.0 - (l2_distance**2) / 2.0)
                    if cosine_similarity < min_similarity:
                        continue
                    entry = MemoryEntry(
                        entry_id=r["entry_id"],
                        lossless_restatement=r["lossless_restatement"],
                        keywords=list(r.get("keywords") or []),
                        timestamp=r.get("timestamp") or None,
                        location=r.get("location") or None,
                        persons=list(r.get("persons") or []),
                        entities=list(r.get("entities") or []),
                        topic=r.get("topic") or None,
                    )
                    entries_with_scores.append((entry, cosine_similarity))
                except Exception as e:
                    print(f"Warning: Failed to parse result: {e}")
                    continue

            return entries_with_scores

        except Exception as e:
            print(f"Error during semantic search with scores: {e}")
            return []

    def keyword_search(self, keywords: List[str], top_k: int = 3) -> List[MemoryEntry]:
        """
        Lexical Layer Search - BM25 keyword matching (Section 3.1)
        l_k = E_sparse(m_k)
        """
        try:
            filtered_keywords = [k.strip() for k in keywords if k and k.strip()]
            if not filtered_keywords or self.table.count_rows() == 0:
                return []

            query = " ".join(filtered_keywords)
            # Remove characters that could break the query parser.
            query = re.sub(r"[^\w\s]", " ", query)
            results = self.table.search(query).limit(top_k).to_list()
            return self._results_to_entries(results)

        except Exception as e:
            print(f"Error during keyword search: {e}")
            return []

    def structured_search(
        self,
        persons: Optional[List[str]] = None,
        timestamp_range: Optional[tuple] = None,
        location: Optional[str] = None,
        entities: Optional[List[str]] = None,
        top_k: Optional[int] = None,
    ) -> List[MemoryEntry]:
        """
        Symbolic Layer Search - Metadata filtering (Section 3.1)
        r_k = E_sym(m_k), filters by timestamps, entities, persons
        """

        try:
            if self.table.count_rows() == 0:
                return []

            if not any([persons, timestamp_range, location, entities]):
                return []

            conditions = []

            if persons:
                conditions.append(
                    "("
                    + " OR ".join([f"array_to_string(persons, ',') LIKE '%{_sql_escape(p)}%'" for p in persons])
                    + ")"
                )

            if location:
                safe_location = _sql_escape(location)
                conditions.append(f"location LIKE '%{safe_location}%'")

            if entities:
                conditions.append(
                    "("
                    + " OR ".join([f"array_to_string(entities, ',') LIKE '%{_sql_escape(e)}%'" for e in entities])
                    + ")"
                )

            if timestamp_range:
                start_time, end_time = timestamp_range
                conditions.append(
                    f"timestamp >= '{_sql_escape(start_time)}' AND timestamp <= '{_sql_escape(end_time)}'"
                )

            where_clause = " AND ".join(conditions)
            query = self.table.search().where(where_clause, prefilter=True)

            if top_k:
                query = query.limit(top_k)

            results = query.to_list()
            return self._results_to_entries(results)

        except Exception as e:
            print(f"Error during structured search: {e}")
            return []

    def get_all_entries(self) -> List[MemoryEntry]:
        """Get all memory entries."""
        results = self.table.to_arrow().to_pylist()
        return self._results_to_entries(results)

    def optimize(self):
        """Optimize table after bulk insertions for better query performance."""
        self.table.optimize()
        print("Table optimized")

    def clear(self):
        """Clear all data and reinitialize table."""
        if self.table_name in _list_table_names(self.db):
            self.db.drop_table(self.table_name)

        self._fts_initialized = False
        self._init_table()
        print("Database cleared")

    def delete_entries(self, entry_ids: List[str]) -> int:
        """
        Delete memory entries by their entry_ids.

        Args:
            entry_ids: List of entry_id strings to delete

        Returns:
            Number of entries deleted
        """
        if not entry_ids:
            return 0

        try:
            if self.table.count_rows() == 0:
                return 0

            safe_entry_ids = [str(eid).strip() for eid in entry_ids if str(eid).strip()]
            if not safe_entry_ids:
                return 0

            # LanceDB exposes a SQL-like predicate API rather than bound
            # parameters. Escape every literal before constructing the
            # predicate so an entry ID cannot alter the delete expression.
            placeholders = ", ".join(
                f"'{_sql_escape(eid)}'"
                for eid in safe_entry_ids
            )
            where_clause = f"entry_id IN ({placeholders})"

            self.table.delete(where_clause)
            deleted_count = len(safe_entry_ids)
            print(f"Deleted {deleted_count} memory entries")
            return deleted_count

        except Exception as e:
            print(f"Error during delete: {e}")
            return 0

    def drop_table(self):
        """Drop the current table and release the handle.

        Used as end-of-rollout cleanup: the table is removed permanently, so
        the in-memory handle is cleared as well (LanceDB keeps serving the
        deleted dataset through a stale handle, which later fails with
        "Object ... not found" once files are collected).
        """
        if self.table_name in _list_table_names(self.db):
            self.db.drop_table(self.table_name)
            print(f"Dropped table: {self.table_name}")
        self.table = None
        self._fts_initialized = False

    def close(self):
        """Release LanceDB connection. Does not delete data."""
        self.table = None
        self.db = None
