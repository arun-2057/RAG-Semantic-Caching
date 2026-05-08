"""Test mode and dependency injection utilities for RAG pipeline."""

import logging
from typing import Dict, Any, Optional, List
from unittest.mock import Mock
import numpy as np

from src.types import QueryResult, PipelineMetrics
from src.embedding import EmbeddingModel
from src.vector_store import VectorStore
from src.redis_cache import RedisSemanticCache
from src.llm_interface import LLMInterface

logger = logging.getLogger(__name__)


class MockEmbeddingModel:
    """Mock embedding model for testing."""
    
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.vector = np.random.randn(dimension).astype(np.float32)
    
    def encode(self, texts: List[str], show_progress: bool = False) -> np.ndarray:
        """Return mock embeddings for testing."""
        if isinstance(texts, str):
            texts = [texts]
        
        # Return consistent mock vectors
        vectors = []
        for text in texts:
            # Use hash of text to create consistent but different vectors
            hash_val = hash(text) % 1000
            mock_vector = self.vector + hash_val * 0.01
            vectors.append(mock_vector)
        
        return np.array(vectors)


class MockLLMInterface:
    """Mock LLM interface for testing."""
    
    def __init__(self, model_name: str = "mock-model", use_4bit: bool = False):
        self.model_name = model_name
        self.use_4bit = use_4bit
        self.response_counter = 0
    
    def create_rag_prompt(self, context: str, question: str) -> str:
        """Create mock RAG prompt."""
        return f"Mock prompt for: {question}\nContext: {context}"
    
    def generate(self, prompt: str) -> str:
        """Generate mock response."""
        responses = [
            "This is a mock answer for testing purposes.",
            "Here's a simulated response from the LLM.",
            "Mock generated content for testing the pipeline.",
            "This is a test response to verify functionality.",
            "Simulated LLM output for unit testing."
        ]
        
        response = responses[self.response_counter % len(responses)]
        self.response_counter += 1
        return response


class MockRedisSemanticCache:
    """Mock Redis cache for testing."""
    
    def __init__(self, embedding_model, **kwargs):
        self.embedding_model = embedding_model
        self.cache_data = {}
        self.threshold = kwargs.get('similarity_threshold', 0.92)
    
    def check(self, query: str) -> Optional[str]:
        """Mock cache check - always returns None for testing."""
        return None
    
    def add(self, query: str, answer: str):
        """Mock cache add."""
        self.cache_data[query] = answer
    
    def clear(self):
        """Mock cache clear."""
        self.cache_data.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """Mock cache stats."""
        return {
            "size": len(self.cache_data),
            "threshold": self.threshold,
            "ttl_seconds": 3600,
            "max_cache_size": 1000,
            "backend": "MockRedis"
        }


class TestableRAGPipeline:
    """RAG pipeline with testability hooks and dependency injection."""
    
    def __init__(self,
                 embedding_model: Optional[EmbeddingModel] = None,
                 llm_interface: Optional[LLMInterface] = None,
                 cache: Optional[RedisSemanticCache] = None,
                 vector_store: Optional[VectorStore] = None,
                 test_mode: bool = False):
        
        self.test_mode = test_mode
        
        # Dependency injection
        self.embedding_model = embedding_model or (
            MockEmbeddingModel() if test_mode else EmbeddingModel()
        )
        
        self.llm = llm_interface or (
            MockLLMInterface() if test_mode else LLMInterface()
        )
        
        self.cache = cache or (
            MockRedisSemanticCache(self.embedding_model) if test_mode else RedisSemanticCache(self.embedding_model)
        )
        
        self.vector_store = vector_store or VectorStore(self.embedding_model)
        
        self.metrics = {"cache_hits": 0, "cache_misses": 0, "total_queries": 0}
        
        if test_mode:
            logger.info("Running in TEST MODE with mock components")
    
    def query(self, question: str, k: int = 3, verbose: bool = True, correlation_id: Optional[str] = None) -> QueryResult:
        """Process a query through the full pipeline."""
        start_time = 0.0 if self.test_mode else time.time()
        self.metrics["total_queries"] += 1
        
        if self.test_mode:
            logger.info(f"[TEST MODE] Processing query: {question[:100]}...")
        
        # Check cache
        cached_answer = self.cache.check(question)
        if cached_answer:
            self.metrics["cache_hits"] += 1
            latency = 0.01 if self.test_mode else (time.time() - start_time)
            return QueryResult(
                question=question,
                answer=cached_answer,
                context=None,
                latency=latency,
                cache_hit=True,
                retrieval_scores=None,
                correlation_id=correlation_id
            )
        
        self.metrics["cache_misses"] += 1
        
        # Retrieve context
        if self.test_mode:
            # Return mock context
            context = "This is mock context for testing purposes. It contains relevant information about the query."
            scores = [0.8, 0.6, 0.4]
        else:
            context, scores = self.retrieve_context(question, k=k)
        
        # Generate answer
        prompt = self.llm.create_rag_prompt(context, question)
        answer = self.llm.generate(prompt)
        
        # Add to cache
        self.cache.add(question, answer)
        
        latency = 0.05 if self.test_mode else (time.time() - start_time)
        
        if verbose:
            logger.info(f"Answer: {answer[:200]}...")
            logger.info(f"Latency: {latency:.2f}s")
        
        return QueryResult(
            question=question,
            answer=answer,
            context=context,
            latency=latency,
            cache_hit=False,
            retrieval_scores=scores,
            correlation_id=correlation_id
        )
    
    def retrieve_context(self, query: str, k: int = 3) -> tuple[str, List[float]]:
        """Retrieve relevant chunks and combine into context."""
        chunks, scores = self.vector_store.search(query, k=k)
        context = "\n\n---\n\n".join(chunks)
        return context, scores
    
    def get_metrics(self) -> PipelineMetrics:
        """Return pipeline performance metrics."""
        total = max(self.metrics["total_queries"], 1)
        cache_hit_rate = self.metrics["cache_hits"] / total
        return PipelineMetrics(
            total_queries=self.metrics["total_queries"],
            cache_hits=self.metrics["cache_hits"],
            cache_misses=self.metrics["cache_misses"],
            cache_hit_rate=cache_hit_rate,
            cache_stats=self.cache.get_stats()
        )
    
    def save_state(self):
        """Save cache state."""
        logger.info("Cache state saved.")


def create_test_pipeline() -> TestableRAGPipeline:
    """Create a RAG pipeline in test mode with mock components."""
    return TestableRAGPipeline(test_mode=True)


def create_production_pipeline() -> TestableRAGPipeline:
    """Create a RAG pipeline in production mode with real components."""
    return TestableRAGPipeline(test_mode=False)


# Import time here to avoid circular imports
import time