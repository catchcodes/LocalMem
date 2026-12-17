"""Pure-python helpers: JSON cleaning/parsing, models, config env handling."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# training.localmem_utils JSON helpers
# ---------------------------------------------------------------------------
def test_clean_json_string_removes_trailing_commas():
    from training.localmem_utils import clean_json_string

    dirty = '{"a": [1, 2, 3,], "b": {"c": 1,},}'
    assert json.loads(clean_json_string(dirty)) == {"a": [1, 2, 3], "b": {"c": 1}}


def test_extract_json_from_code_fence():
    from training.localmem_utils import extract_json

    text = 'Here you go:\n```json\n{"answer": "Shanghai"}\n```\ndone.'
    assert extract_json(text) == {"answer": "Shanghai"}


def test_extract_json_passthrough_list():
    from training.localmem_utils import extract_json

    payload = [{"lossless_restatement": "x"}]
    assert extract_json(json.dumps(payload)) == payload


def test_extract_json_returns_empty_list_on_unparseable_text():
    """``extract_json`` documents a silent ``[]`` fallback; ``extract_json_strict``
    is the variant that raises."""
    from training.localmem_utils import JSONParseError, extract_json, extract_json_strict

    assert extract_json("no json here at all") == []
    with pytest.raises(JSONParseError):
        extract_json_strict("no json here at all")


def test_clean_json_string_strips_comments():
    """`clean_json_string` removes comments and trailing commas; stripping code
    fences is `extract_json`'s responsibility."""
    from training.localmem_utils import clean_json_string

    messy = '{\n  // a comment\n  "a": [1, 2,],\n  /* block */\n  "b": 2,\n}'
    assert json.loads(clean_json_string(messy)) == {"a": [1, 2], "b": 2}


# ---------------------------------------------------------------------------
# models.memory_entry
# ---------------------------------------------------------------------------
def test_dialogue_str_includes_timestamp():
    from models.memory_entry import Dialogue

    dialogue = Dialogue(dialogue_id=1, speaker="Alice", content="hi", timestamp="2025-01-01T00:00:00")
    assert str(dialogue) == "[2025-01-01T00:00:00] Alice: hi"


def test_dialogue_str_without_timestamp():
    from models.memory_entry import Dialogue

    assert str(Dialogue(dialogue_id=1, speaker="Bob", content="yo")) == "Bob: yo"


def test_memory_entry_requires_lossless_restatement():
    from models.memory_entry import MemoryEntry

    with pytest.raises(Exception):
        MemoryEntry()


def test_memory_entry_defaults_are_empty_containers():
    from models.memory_entry import MemoryEntry

    entry = MemoryEntry(lossless_restatement="fact")
    assert entry.keywords == []
    assert entry.persons == []
    assert entry.entities == []
    assert entry.timestamp is None
    assert entry.entry_id


def test_memory_entry_to_dict_has_no_media_key():
    """The media layer was removed; ``_to_dict`` must not reference it."""
    from models.memory_entry import MemoryEntry

    payload = MemoryEntry(lossless_restatement="fact", topic="t")._to_dict()
    assert "media_refs" not in payload
    assert set(payload) == {
        "entry_id",
        "lossless_restatement",
        "keywords",
        "timestamp",
        "location",
        "persons",
        "entities",
        "topic",
    }


def test_memory_entry_json_schema_example_present():
    from models.memory_entry import MemoryEntry

    assert "example" in json.dumps(MemoryEntry.model_json_schema())


# ---------------------------------------------------------------------------
# config.py environment handling (subprocess for isolation)
# ---------------------------------------------------------------------------
def _load_config(env_overrides):
    env = {**os.environ, **env_overrides}
    code = textwrap.dedent(
        """
        import json
        import config
        print(json.dumps({
            "tier": config.MAX_TIER,
            "window": config.WINDOW_SIZE,
            "dim": config.EMBEDDING_DIMENSION,
            "route": config.ROUTE_MODE,
            "fallback": config.ALLOW_EMBEDDING_FALLBACK,
            "lancedb": config.LANCEDB_PATH,
        }))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_config_reads_environment_overrides():
    loaded = _load_config(
        {
            "EMBEDDING_DIMENSION": "512",
            "ROUTE_MODE": "TIER",
            "MAX_TIER": "3",
            "WINDOW_SIZE": "24",
            "ALLOW_EMBEDDING_FALLBACK": "yes",
            "LANCEDB_PATH": "/tmp/localmem-test-db",
        }
    )
    assert loaded["tier"] == 3
    assert loaded["window"] == 24
    assert loaded["dim"] == 512
    assert loaded["route"] == "tier"
    assert loaded["fallback"] is True
    assert loaded["lancedb"] == "/tmp/localmem-test-db"


def test_config_rejects_non_integer_dimension():
    with pytest.raises(subprocess.CalledProcessError):
        _load_config({"EMBEDDING_DIMENSION": "not-a-number"})


# ---------------------------------------------------------------------------
# EmbeddingModel default path resolution (no model download)
# ---------------------------------------------------------------------------
def test_qwen3_default_path_is_repo_relative():
    import utils.embedding as embedding_module

    repo_root = Path(embedding_module.__file__).resolve().parents[1]
    assert embedding_module._REPO_ROOT == repo_root


# ---------------------------------------------------------------------------
# data-preprocess CLIs
# ---------------------------------------------------------------------------
def test_sft_data_preprocess_skips_invalid_records(tmp_path):
    from training.sft_data_preprocess import build_records

    source = tmp_path / "builder.jsonl"
    source.write_text(
        "\n".join(
            [
                json.dumps({"messages": [{"role": "user", "content": "u"}], "response": "[]"}),
                json.dumps({"messages": [], "response": "[]"}),
                json.dumps({"messages": [{"role": "user", "content": "u"}]}),
                "",
            ]
        ),
        encoding="utf-8",
    )
    records, skipped = build_records(source)
    assert len(records) == 1
    assert skipped == 2
    assert records[0]["messages"][-1]["role"] == "assistant"


def test_sft_data_preprocess_rejects_invalid_json(tmp_path):
    from training.sft_data_preprocess import build_records

    source = tmp_path / "bad.jsonl"
    source.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        build_records(source)


def test_compute_f1_and_em():
    from training.eval_utils import compute_em, compute_f1

    assert compute_em("Shanghai", "Shanghai") == 1.0
    assert compute_em("Shanghai", "Beijing") == 0.0
    assert compute_f1("Alice moved to Shanghai", "Alice moved to Shanghai") == pytest.approx(1.0)
    assert compute_f1("", "") == pytest.approx(1.0)
    assert compute_f1("Alice", "") == pytest.approx(0.0)
