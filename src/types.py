"""Type definitions for the RAG pipeline."""

from typing import TypedDict, List, Optional, Any, Dict, Union
from datetime import datetime


class QueryResult(TypedDict):
    """Result from a single RAG query."""
    question: str
    answer: str
    context: Optional[str]
    latency: float
    cache_hit: bool
    retrieval_scores: Optional[List[float]]
    correlation_id: Optional[str]


class PipelineMetrics(TypedDict):
    """Performance metrics for the RAG pipeline."""
    total_queries: int
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    cache_stats: Dict[str, Union[int, float, str]]


class CacheEntry(TypedDict):
    """Structure of a cache entry."""
    answer: str
    timestamp: float
    query_text: str
    embedding: str  # Hex string representation


class EvaluationResult(TypedDict):
    """Result of a single evaluation example."""
    question: str
    answer: str
    ground_truth: str
    latency: float
    cache_hit: bool
    bleu_score: float
    correlation_id: Optional[str]


# Error types for better error handling
class ErrorPayload(TypedDict):
    """Error response payload."""
    error: str
    error_type: str
    correlation_id: Optional[str]
    timestamp: float
    details: Optional[Dict[str, Any]]


# Supported model types
class ModelConfig(TypedDict):
    """Configuration for model interfaces."""
    model_name: str
    use_4bit: bool
    max_new_tokens: int
    temperature: float


# Cache configuration
class CacheConfig(TypedDict):
    """Configuration for semantic cache."""
    similarity_threshold: float
    ttl_seconds: int
    max_cache_size: int
    redis_host: str
    redis_port: int

