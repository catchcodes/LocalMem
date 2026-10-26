"""VectorStore behavior: write/read, three retrieval layers, table lifecycle."""
from __future__ import annotations

import pytest

from models.memory_entry import MemoryEntry


def _entry(text, **kwargs):
    return MemoryEntry(lossless_restatement=text, **kwargs)


def test_add_and_get_roundtrip(vector_store):
    entry = _entry(
        "Alice moved to Shanghai in 2025.",
        keywords=["Alice", "Shanghai"],
        timestamp="2025-01-01T10:00:00",
        location="Shanghai",
        persons=["Alice"],
    )
    vector_store.add_entries([entry])
    stored = vector_store.get_all_entries()
    assert [e.entry_id for e in stored] == [entry.entry_id]
    assert stored[0].keywords == ["Alice", "Shanghai"]


def test_add_empty_list_is_noop(vector_store):
    vector_store.add_entries([])
    assert vector_store.get_all_entries() == []


def test_semantic_search_returns_relevant_entry(vector_store):
    vector_store.add_entries(
        [
            _entry("Alice moved to Shanghai in 2025."),
            _entry("Bob plays chess on weekends."),
        ]
    )
    results = vector_store.semantic_search("Where did Alice move to?", top_k=2)
    assert results
    assert "Shanghai" in results[0].lossless_restatement


def test_keyword_search_matches_lexical_layer(vector_store):
    vector_store.add_entries(
        [
            _entry("Alice moved to Shanghai in 2025.", keywords=["Alice", "Shanghai"]),
            _entry("Bob plays chess on weekends.", keywords=["Bob", "chess"]),
        ]
    )
    results = vector_store.keyword_search(["Shanghai"], top_k=5)
    assert len(results) == 1
    assert "Shanghai" in results[0].lossless_restatement


def test_structured_search_filters_by_person(vector_store):
    vector_store.add_entries(
        [
            _entry("Alice moved to Shanghai.", persons=["Alice"]),
            _entry("Bob plays chess.", persons=["Bob"]),
        ]
    )
    results = vector_store.structured_search(persons=["Alice"], top_k=5)
    assert len(results) == 1
    assert results[0].persons == ["Alice"]


def test_structured_search_filters_by_timestamp_range(vector_store):
    vector_store.add_entries(
        [
            _entry("Early fact.", timestamp="2025-01-01T10:00:00"),
            _entry("Late fact.", timestamp="2025-06-01T10:00:00"),
        ]
    )
    results = vector_store.structured_search(
        timestamp_range=("2025-05-01T00:00:00", "2025-07-01T00:00:00"), top_k=5
    )
    assert len(results) == 1
    assert results[0].lossless_restatement == "Late fact."


def test_structured_search_without_conditions_returns_empty(vector_store):
    vector_store.add_entries([_entry("Alice moved to Shanghai.")])
    assert vector_store.structured_search(top_k=5) == []


def test_drop_table_removes_data_and_handle(vector_store):
    """``drop_table`` is end-of-rollout cleanup: table gone, handle released."""
    from database.vector_store import _list_table_names

    vector_store.add_entries([_entry("Alice moved to Shanghai.")])
    vector_store.drop_table()
    assert vector_store.table is None
    assert vector_store.table_name not in _list_table_names(vector_store.db)


def test_add_entry_after_drop_on_fresh_store(stub_config, tmp_path):
    from database.vector_store import VectorStore

    from tests.conftest import StubEmbedding

    store = VectorStore(config=stub_config, embedding_model=StubEmbedding(), db_path=str(tmp_path / "db"))
    store.add_entries([_entry("Alice moved to Shanghai.")])
    store.drop_table()

    reopened = VectorStore(config=stub_config, embedding_model=StubEmbedding(), db_path=str(tmp_path / "db"))
    reopened.add_entries([_entry("Charlie arrived in Berlin.")])
    entries = reopened.get_all_entries()
    assert len(entries) == 1
    assert "Berlin" in entries[0].lossless_restatement


def test_sql_escape_neutralizes_quotes():
    from database.vector_store import _sql_escape

    assert _sql_escape("O'Brien") == "O''Brien"
    assert _sql_escape("a\\b") == "a\\\\b"


def test_optimize_is_safe_on_empty_store(vector_store):
    vector_store.optimize()


def test_semantic_search_with_scores_is_sorted(vector_store):
    vector_store.add_entries(
        [
            _entry("Alice moved to Shanghai in 2025."),
            _entry("Bob plays chess on weekends."),
        ]
    )
    scored = vector_store.semantic_search_with_scores("Where did Alice move?", top_k=2)
    assert scored
    similarities = [s for _, s in scored]
    assert similarities == sorted(similarities, reverse=True)


@pytest.mark.parametrize("keyword_batch", [[], ["", "  "]])
def test_keyword_search_short_circuits_empty_input(vector_store, keyword_batch):
    """Blank keyword batches must return [] via the guard, not by raising and
    falling into the broad ``except`` handler (which would also swallow real
    LanceDB errors)."""
    vector_store.add_entries([_entry("Alice moved to Shanghai.", keywords=["Alice"])])

    calls = []
    original_search = vector_store.table.search

    def spy_search(*args, **kwargs):
        calls.append(args)
        return original_search(*args, **kwargs)

    vector_store.table.search = spy_search
    try:
        assert vector_store.keyword_search(keyword_batch, top_k=5) == []
    finally:
        del vector_store.table.search

    assert calls == [], f"FTS search should not run for blank input, got {calls!r}"
