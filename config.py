"""Runtime defaults; credentials and local paths can be set through environment variables."""

import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # The dependency is listed in requirements.txt; keep direct imports useful
    # for minimal tooling that only needs the module constants.
    pass


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc

# ============================================================================
# LLM Configuration
# ============================================================================


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "Qwen3.5")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1")
MEMORY_BUILDER_BASE_URL = os.getenv("MEMORY_BUILDER_BASE_URL", "http://localhost:8000/v1")
RETRIEVAL_BASE_URL = os.getenv("RETRIEVAL_BASE_URL", "http://localhost:8000/v1")
# RETRIEVAL_URLS: Optional list of retriever endpoints for load balancing.
# When set (list of strings), TierRetriever will round-robin across these URLs.
# Falls back to RETRIEVAL_BASE_URL if not set or empty.
RETRIEVAL_URLS = [
    url.strip()
    for url in os.getenv("RETRIEVAL_URLS", "").split(",")
    if url.strip()
] or None
RETRIEVAL_JUDGE_BASE_URL = os.getenv("RETRIEVAL_JUDGE_BASE_URL", "http://localhost:8000/v1")

LANCEDB_PATH = os.getenv("LANCEDB_PATH", "./lancedb")
SAVE_DIR = os.getenv("SAVE_DIR", "./outputs")


# Embedding model (local, no API needed)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-0.6b")
EMBEDDING_DIMENSION = _env_int("EMBEDDING_DIMENSION", 1024)  # Qwen3 default
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
ALLOW_EMBEDDING_FALLBACK = _env_bool("ALLOW_EMBEDDING_FALLBACK", False)


# ============================================================================
# Advanced LLM Features
# ============================================================================

# Enable deep thinking mode (for Qwen and compatible models)
# Adds extra_body={"enable_thinking": True} to API calls
# Set to False for OpenAI models (they don't support this)
ENABLE_THINKING = _env_bool("ENABLE_THINKING", False)

# Enable streaming responses (outputs content as it's generated)
USE_STREAMING = _env_bool("USE_STREAMING", False)

# Enable JSON format mode (ensures LLM outputs valid JSON)
# Adds response_format={"type": "json_object"} to API calls
# Helps prevent parsing failures from extra text like ```json
USE_JSON_FORMAT = _env_bool("USE_JSON_FORMAT", False)


# ============================================================================
# Memory Building Parameters
# ============================================================================

# Number of dialogues per window (for locomo; for other dataset, please finetune it)
WINDOW_SIZE = _env_int("WINDOW_SIZE", 40)

# Window overlap size: the last `overlap_size` dialogues are re-fed into the
# next window so cross-window coreference/time resolution has continuity.
OVERLAP_SIZE = _env_int("OVERLAP_SIZE", 2)

# Token-based window size (alternative to dialogue count)
# If USE_TOKEN_WINDOW=True, window triggers when buffer exceeds this token count
WINDOW_TOKEN_SIZE = _env_int("WINDOW_TOKEN_SIZE", 1000)
USE_TOKEN_WINDOW = _env_bool("USE_TOKEN_WINDOW", False)  # Set to True to use token-based window instead of dialogue count

# ============================================================================
# Retrieval Parameters (can be adjusted to balance between token usage and performance)
# ============================================================================

# Max entries returned by semantic search (vector similarity)
SEMANTIC_TOP_K = 25

# Max entries returned by keyword search (BM25 matching)
KEYWORD_TOP_K = 5

# Max entries returned by structured search (metadata filtering)
STRUCTURED_TOP_K = 5


# ============================================================================
# Database Configuration
# ============================================================================


# Memory table name
MEMORY_TABLE_NAME = "memory_entries"


# ============================================================================
# Parallel Processing Configuration
# ============================================================================

# Memory Building Parallel Processing
ENABLE_PARALLEL_PROCESSING = True
MAX_PARALLEL_WORKERS = 16  # Number of parallel workers for memory building

# Retrieval Parallel Processing
ENABLE_PARALLEL_RETRIEVAL = True
MAX_RETRIEVAL_WORKERS = 3  # Number of parallel workers for retrieval queries

# Planning and Reflection Configuration
ENABLE_PLANNING = True
ENABLE_REFLECTION = False
MAX_REFLECTION_ROUNDS = 3


# ============================================================================
# Route Mode Configuration (Standard / Tier Retriever)
# ============================================================================

MAX_TIER = _env_int("MAX_TIER", 4)
if not 1 <= MAX_TIER <= 5:
    raise ValueError("MAX_TIER must be between 1 and 5")
if not 0 <= OVERLAP_SIZE < WINDOW_SIZE or WINDOW_TOKEN_SIZE <= 0:
    raise ValueError("Require 0 <= OVERLAP_SIZE < WINDOW_SIZE and WINDOW_TOKEN_SIZE > 0")

ROUTE_MODE = os.getenv("ROUTE_MODE", "standard").strip().lower()

# Minimum cosine similarity for tier retrieval pruning.
# semantic_search_with_scores drops entries below this value.
SEMANTIC_PRUNE_THRESHOLD = 0.0


# ============================================================================
# LLM-as-Judge Configuration
# ============================================================================

JUDGE_API_KEY = os.getenv("JUDGE_API_KEY", "")
JUDGE_BASE_URL = os.getenv("JUDGE_BASE_URL", "http://localhost:8000/v1")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "Qwen3.5")

# Judge specific settings
JUDGE_ENABLE_THINKING = False  # Usually false for evaluation tasks
JUDGE_USE_STREAMING = False  # Usually false for evaluation
JUDGE_TEMPERATURE = 0.3

synthesis_prompt = "default"


# Training service configuration. Override these values through environment
# variables instead of editing a tracked source file.
LLM_BASE_PORT = _env_int("LOCALMEM_LLM_BASE_PORT", 6000)
NUM_LLM_INSTANCES = _env_int("LOCALMEM_NUM_LLM_INSTANCES", 2)
EMBEDDING_BASE_PORT = _env_int("LOCALMEM_EMBEDDING_BASE_PORT", 5000)
TRAINING_DB_PATH = os.getenv("LOCALMEM_TRAINING_DB_PATH", "./memory_database")
STUDENT_MODEL = os.getenv("LOCALMEM_STUDENT_MODEL", LLM_MODEL)
