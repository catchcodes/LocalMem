"""Shared pytest fixtures for the LocalMem test-suite.

These tests run without network access, GPUs, or model services. They exercise
the storage layer with a deterministic stub embedding model, plus the
pure-python parsing/configuration helpers.
"""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STUB_DIM = 32


class StubEmbedding:
    """Deterministic bag-of-words embedding stub.

    Every token maps to one dimension, so cosine similarity between a query
    and a document reflects token overlap. This is enough to exercise the
    LanceDB storage/retrieval plumbing without downloading a model.
    """

    dimension = STUB_DIM

    def encode(self, texts, is_query: bool = False):
        if isinstance(texts, str):
            texts = [texts]
        vectors = np.zeros((len(texts), STUB_DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in str(text).lower().split():
                token = token.strip(".,?!:;\"'()[]")
                if token:
                    vectors[row, zlib.crc32(token.encode()) % STUB_DIM] += 1.0
            norm = np.linalg.norm(vectors[row])
            if norm:
                vectors[row] /= norm
        return vectors

    def encode_single(self, text, is_query: bool = False):
        return self.encode([text], is_query=is_query)[0]

    def encode_query(self, texts, is_query: bool = True):
        return self.encode(texts, is_query=True)

    def encode_documents(self, documents):
        return self.encode(documents, is_query=False)

    def close(self):
        pass


class StubConfig:
    """Minimal config namespace accepted by VectorStore."""

    EMBEDDING_MODEL = "stub"
    EMBEDDING_DIMENSION = STUB_DIM
    LANCEDB_PATH = "./lancedb"
    MEMORY_TABLE_NAME = "memory_entries"


@pytest.fixture()
def stub_config(tmp_path):
    config = StubConfig()
    config.LANCEDB_PATH = str(tmp_path / "db")
    return config


@pytest.fixture()
def vector_store(stub_config, tmp_path):
    from database.vector_store import VectorStore

    return VectorStore(config=stub_config, embedding_model=StubEmbedding(), db_path=str(tmp_path / "db"))
