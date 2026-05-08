"""Central configuration constants and settings for the RAG semantic cache system."""

from pathlib import Path
import logging
import os
from typing import Final

# Base directories
BASE_DIR: Final[Path] = Path(__file__).parent.parent

# Redis settings - Docker aware
REDIS_HOST: Final[str] = os.environ.get("REDIS_HOST", "localhost")
REDIS_PORT: Final[int] = int(os.environ.get("REDIS_PORT", "6379"))
DATA_DIR: Final[Path] = BASE_DIR / "data"
DOCS_DIR: Final[Path] = BASE_DIR / "docs"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
DOCS_DIR.mkdir(exist_ok=True)

# Corpus settings
CORPUS_URL: Final[str] = "https://www.gutenberg.org/files/1661/1661-0.txt"
CORPUS_FILENAME: Final[str] = "sherlock.txt"

# Chunking settings (token-aware if tiktoken available)
CHUNK_SIZE_TOKENS: Final[int] = 256          # Fallback to words * 4 if tiktoken unavailable
CHUNK_OVERLAP_TOKENS: Final[int] = 25

# Embedding model
EMBEDDING_MODEL_NAME: Final[str] = "all-MiniLM-L6-v2"

# FAISS index paths
INDEX_PATH: Final[Path] = DATA_DIR / "vector_store.index"
CHUNKS_PATH: Final[Path] = DATA_DIR / "chunks.pkl"

# Cache settings
CACHE_PATH: Final[Path] = DATA_DIR / "cache.pkl"
CACHE_SIMILARITY_THRESHOLD: Final[float] = 0.92
CACHE_TTL_SECONDS: Final[int] = 3600         # 1 hour

# LLM settings
LLM_MODEL_NAME: Final[str] = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
USE_4BIT: Final[bool] = False
MAX_NEW_TOKENS: Final[int] = 128
TEMPERATURE: Final[float] = 0.1

# Retrieval settings
TOP_K: Final[int] = 3

# Logging
LOG_LEVEL: Final[str] = "INFO"
LOG_FORMAT: Final[str] = "%(asctime)s - %(levelname)s - %(message)s"

# Module-level flag to prevent multiple basicConfig calls
_logging_configured: bool = False

def setup_logging() -> None:
    """Configure logging for the entire package.
    
    Ensures logging is configured only once across the application lifecycle.
    Uses the configured log level and format from module constants.
    """
    global _logging_configured
    if _logging_configured:
        return
    
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format=LOG_FORMAT,
        datefmt="%H:%M:%S"
    )
    _logging_configured = True

def get_redis_url() -> str:
    """Get the Redis connection URL with proper protocol."""
    return f"redis://{REDIS_HOST}:{REDIS_PORT}"

def validate_config() -> tuple[bool, list[str]]:
    """Validate configuration settings.
    
    Returns:
        Tuple of (is_valid, list_of_errors)
    """
    errors = []
    
    if REDIS_PORT < 1 or REDIS_PORT > 65535:
        errors.append(f"Invalid REDIS_PORT: {REDIS_PORT}")
    
    if CACHE_SIMILARITY_THRESHOLD < 0 or CACHE_SIMILARITY_THRESHOLD > 1:
        errors.append(f"Invalid CACHE_SIMILARITY_THRESHOLD: {CACHE_SIMILARITY_THRESHOLD}")
    
    if TOP_K < 1:
        errors.append(f"Invalid TOP_K: {TOP_K}")
    
    if TEMPERATURE < 0 or TEMPERATURE > 2:
        errors.append(f"Invalid TEMPERATURE: {TEMPERATURE}")
    
    return (len(errors) == 0, errors)