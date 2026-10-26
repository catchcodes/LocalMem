"""
Embedding utilities - Generate vector embeddings using SentenceTransformers
Supports Qwen3 Embedding models through SentenceTransformers interface
"""

from pathlib import Path
from typing import List

import httpx
import numpy as np

# Repository root, so default model paths resolve regardless of the current
# working directory. Users running evaluation scripts from another directory
# (or importing the package after installation) still find `pretrained/`.
_REPO_ROOT = Path(__file__).resolve().parents[1]


class EmbeddingModel:
    """
    Embedding model using SentenceTransformers (supports Qwen3 and other models)
    """

    def __init__(self, config, model_name: str = None, use_optimization: bool = True):
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.use_optimization = use_optimization
        self.allow_fallback = getattr(config, "ALLOW_EMBEDDING_FALLBACK", False)
        self.expected_dimension = getattr(config, "EMBEDDING_DIMENSION", None)

        print(f"Loading embedding model: {self.model_name}")

        # Check if it's a Qwen3 model (through SentenceTransformers)
        if self.model_name.startswith("qwen3") or self.model_name.startswith("Qwen3"):
            self._init_qwen3_sentence_transformer()
        else:
            self._init_standard_sentence_transformer()

    def _init_qwen3_sentence_transformer(self):
        """Initialize Qwen3 model using SentenceTransformers"""
        try:
            from sentence_transformers import SentenceTransformer

            qwen3_models = {
                "qwen3-0.6b": str(_REPO_ROOT / "pretrained" / "Qwen3-Embedding-0.6B"),
                "qwen3-4b": str(_REPO_ROOT / "pretrained" / "Qwen3-Embedding-4B"),
                "qwen3-8b": str(_REPO_ROOT / "pretrained" / "Qwen3-Embedding-8B"),
            }
            model_path = qwen3_models.get(self.model_name.lower(), self.model_name)
            print(f"Loading Qwen3 model via SentenceTransformers: {model_path}")

            # Initialize with optimization settings
            if self.use_optimization:
                try:
                    # Try to use flash_attention_2 and left padding for better performance
                    self.model = SentenceTransformer(
                        model_path,
                        model_kwargs={"attn_implementation": "flash_attention_2", "device_map": "auto"},
                        tokenizer_kwargs={"padding_side": "left"},
                        trust_remote_code=True,
                    )
                    print("Qwen3 loaded with flash_attention_2 optimization")
                except Exception as e:
                    print(f"Flash attention failed ({e}), using standard loading...")
                    self.model = SentenceTransformer(model_path, trust_remote_code=True)
            else:
                self.model = SentenceTransformer(model_path, trust_remote_code=True)

            self.dimension = self.model.get_sentence_embedding_dimension()
            self._validate_dimension()
            self.model_type = "qwen3_sentence_transformer"

            # Check if Qwen3 supports query prompts
            self.supports_query_prompt = hasattr(self.model, "prompts") and "query" in getattr(
                self.model, "prompts", {}
            )

            print(f"Qwen3 model loaded successfully with dimension: {self.dimension}")
            if self.supports_query_prompt:
                print("Query prompt support detected")

        except Exception as e:
            if not self.allow_fallback:
                raise RuntimeError(
                    f"Failed to load embedding model {self.model_name!r}. "
                    "Set ALLOW_EMBEDDING_FALLBACK=true only when a dimension-compatible fallback is intended."
                ) from e
            print(f"Failed to load Qwen3 model: {e}")
            print("Falling back to default SentenceTransformers model...")
            self._fallback_to_sentence_transformer()

    def _init_standard_sentence_transformer(self):
        """Initialize standard SentenceTransformer model"""
        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(self.model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
            self._validate_dimension()
            self.model_type = "sentence_transformer"
            self.supports_query_prompt = False
            print(f"SentenceTransformer model loaded with dimension: {self.dimension}")
        except Exception as e:
            print(f"Failed to load SentenceTransformer model: {e}")
            raise

    def _fallback_to_sentence_transformer(self):
        """Fallback to default SentenceTransformer model"""
        fallback_model = "sentence-transformers/all-MiniLM-L6-v2"
        print(f"Using fallback model: {fallback_model}")
        self.model_name = fallback_model
        self._init_standard_sentence_transformer()

    def _validate_dimension(self) -> None:
        if self.expected_dimension is not None and self.dimension != self.expected_dimension:
            raise ValueError(
                f"Embedding model {self.model_name!r} returns dimension {self.dimension}, "
                f"but EMBEDDING_DIMENSION={self.expected_dimension}. "
                "Update the configuration before creating or opening a LanceDB table."
            )

    def encode(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        """
        Encode list of texts to vectors

        Args:
        - texts: List of texts to encode
        - is_query: Whether these are query texts (for Qwen3 prompt optimization)
        """
        if isinstance(texts, str):
            texts = [texts]

        # Use query prompt for Qwen3 models when encoding queries
        if self.model_type == "qwen3_sentence_transformer" and self.supports_query_prompt and is_query:
            return self._encode_with_query_prompt(texts)
        else:
            return self._encode_standard(texts)

    def encode_single(self, text: str, is_query: bool = False) -> np.ndarray:
        """
        Encode single text

        Args:
        - text: Text to encode
        - is_query: Whether this is a query text (for Qwen3 prompt optimization)
        """
        return self.encode([text], is_query=is_query)[0]

    def encode_query(self, queries: List[str]) -> np.ndarray:
        """
        Encode queries with optimal settings for Qwen3
        """
        return self.encode(queries, is_query=True)

    def encode_documents(self, documents: List[str]) -> np.ndarray:
        """
        Encode documents (no query prompt)
        """
        return self.encode(documents, is_query=False)

    def _encode_with_query_prompt(self, texts: List[str]) -> np.ndarray:
        """Encode texts using Qwen3 query prompt"""
        try:
            embeddings = self.model.encode(
                texts,
                prompt_name="query",  # Use Qwen3's query prompt
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            return embeddings
        except Exception as e:
            print(f"Query prompt encoding failed: {e}, falling back to standard encoding")
            return self._encode_standard(texts)

    def _encode_standard(self, texts: List[str]) -> np.ndarray:
        """Encode texts using standard method"""
        embeddings = self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return embeddings


class EmbeddingAPIClient:
    def __init__(self, config, base_url: str, api_key: str = None):
        if not base_url:
            raise ValueError("An embedding API base URL is required")

        self.base_url = base_url.rstrip("/")
        self.model_name = config.EMBEDDING_MODEL
        self.api_key = api_key or ""
        self.dimension = config.EMBEDDING_DIMENSION

        self.max_chars = 8000

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self.client = httpx.AsyncClient(
            timeout=600.0,
            limits=httpx.Limits(max_connections=500, max_keepalive_connections=100, keepalive_expiry=30.0),
            headers=headers,
        )

    def _truncate_by_char(self, text: str) -> str:
        if len(text) > self.max_chars:
            return text[: self.max_chars]
        return text

    async def close(self):
        """Close the underlying HTTP client.

        This is best-effort cleanup called at the end of a (successfully
        completed) rollout sample. If a prior request already errored out
        (timeout / connection reset) the underlying httpcore/uvloop
        transport can end up in a half-torn-down state where a second
        `aclose()` raises (e.g. uvloop's
        ``RuntimeError: unable to perform operation on <TCPTransport
        closed=True ...>; the handler is closed``). Swallow such cleanup
        errors instead of letting them propagate -- crashing here would
        discard an otherwise fully-computed, successful sample and (via
        ``asyncio.gather`` in the caller) abort every sibling sample in the
        same rollout group.
        """
        try:
            await self.client.aclose()
        except Exception as e:
            print(f"[EmbeddingAPIClient] close() failed (ignored): {e}")

    async def encode(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]

        processed_texts = [self._truncate_by_char(t) for t in texts]

        response = await self.client.post(
            f"{self.base_url}/embeddings", json={"input": processed_texts, "model": self.model_name}
        )
        response.raise_for_status()
        data = response.json()

        embeddings = np.asarray([item["embedding"] for item in data["data"]], dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding service returned shape {embeddings.shape}, expected dimension {self.dimension}"
            )
        return embeddings

    async def encode_single(self, text: str, is_query: bool = False) -> np.ndarray:
        arr = await self.encode([text], is_query=is_query)
        return arr[0]

    async def encode_documents(self, documents: List[str]) -> np.ndarray:
        return await self.encode(documents, is_query=False)


class EmbeddingSyncAPIClient:
    """Synchronous OpenAI-compatible embedding client for ``VectorStore``.

    The core LanceDB store is synchronous. Training rollouts execute store
    operations in worker threads and use this client there instead of sharing
    an ``httpx.AsyncClient`` across event loops.
    """

    def __init__(self, config, base_url: str, api_key: str = None):
        if not base_url:
            raise ValueError("An embedding API base URL is required")

        self.base_url = base_url.rstrip("/")
        self.model_name = config.EMBEDDING_MODEL
        self.api_key = api_key or ""
        self.dimension = config.EMBEDDING_DIMENSION
        self.max_chars = 8000
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        self.client = httpx.Client(
            timeout=600.0,
            limits=httpx.Limits(max_connections=500, max_keepalive_connections=100, keepalive_expiry=30.0),
            headers=headers,
        )

    def _truncate_by_char(self, text: str) -> str:
        return text[: self.max_chars] if len(text) > self.max_chars else text

    def encode(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]

        response = self.client.post(
            f"{self.base_url}/embeddings",
            json={
                "input": [self._truncate_by_char(text) for text in texts],
                "model": self.model_name,
            },
        )
        response.raise_for_status()
        data = response.json()
        embeddings = np.asarray([item["embedding"] for item in data["data"]], dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding service returned shape {embeddings.shape}, expected dimension {self.dimension}"
            )
        return embeddings

    def encode_single(self, text: str, is_query: bool = False) -> np.ndarray:
        return self.encode([text], is_query=is_query)[0]

    def encode_documents(self, documents: List[str]) -> np.ndarray:
        return self.encode(documents, is_query=False)

    def close(self) -> None:
        self.client.close()
