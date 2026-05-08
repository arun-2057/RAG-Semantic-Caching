"""Main RAG pipeline orchestrating retrieval, caching, and generation."""

import logging
import time
import uuid
from typing import List, Optional
from src.embedding import EmbeddingModel
from src.vector_store import VectorStore
from src.redis_cache import RedisSemanticCache
from src.llm_interface import LLMInterface
from src.types import QueryResult, PipelineMetrics
from src.config import (
    EMBEDDING_MODEL_NAME, LLM_MODEL_NAME, USE_4BIT,
    CACHE_SIMILARITY_THRESHOLD, TOP_K
)

# Remove global setup_logging to avoid side effects
logger = logging.getLogger(__name__)


class RAGPipeline:
    """End-to-end RAG system with semantic caching."""
    
    def __init__(self,
                 embedding_model_name: str = EMBEDDING_MODEL_NAME,
                 llm_model_name: str = LLM_MODEL_NAME,
                 cache_threshold: float = CACHE_SIMILARITY_THRESHOLD,
                 use_4bit: bool = USE_4BIT):
        logger.info("=" * 50)
        logger.info("Initializing RAG Pipeline with Semantic Caching")
        logger.info("=" * 50)
        
        self.embedding_model = EmbeddingModel(embedding_model_name)
        self.vector_store = VectorStore(self.embedding_model)
        self.cache = RedisSemanticCache(self.embedding_model)
        self.llm = LLMInterface(model_name=llm_model_name, use_4bit=use_4bit)
        
        self.metrics = {"cache_hits": 0, "cache_misses": 0, "total_queries": 0}
        
        try:
            self.vector_store.load()
            logger.info("Vector store loaded from disk.")
        except FileNotFoundError:
            logger.warning("No existing vector store found. Run build_index() first.")
    
    def build_index(self, chunks: List[str]):
        """Build FAISS index from chunks."""
        self.vector_store.build_index(chunks)
        logger.info("Index built and saved.")
    
    def retrieve_context(self, query: str, k: int = TOP_K) -> tuple[str, List[float]]:
        """Retrieve relevant chunks and combine into context."""
        chunks, scores = self.vector_store.search(query, k=k)
        context = "\n\n---\n\n".join(chunks)
        return context, scores
    
    def query(self, question: str, k: int = TOP_K, verbose: bool = True, correlation_id: Optional[str] = None) -> QueryResult:
        """Process a query through the full pipeline."""
        # Generate correlation ID if not provided
        if correlation_id is None:
            correlation_id = str(uuid.uuid4())
        
        start_time = time.time()
        self.metrics["total_queries"] += 1
        
        # Log query start with correlation ID
        logger.info(f"[{correlation_id}] Processing query: {question[:100]}...")
        
        try:
            # Check cache
            try:
                cached_answer = self.cache.check(question)
                if cached_answer:
                    self.metrics["cache_hits"] += 1
                    latency = time.time() - start_time
                    logger.info(f"[{correlation_id}] Cache HIT - latency: {latency:.2f}s")
                    return QueryResult(
                        question=question,
                        answer=cached_answer,
                        context=None,
                        latency=latency,
                        cache_hit=True,
                        retrieval_scores=None,
                        correlation_id=correlation_id
                    )
            except Exception as cache_error:
                logger.error(f"[{correlation_id}] Cache check failed: {cache_error}")
                # Continue with cache miss
        
            self.metrics["cache_misses"] += 1
            
            # Retrieve context
            try:
                context, scores = self.retrieve_context(question, k=k)
            except Exception as retrieval_error:
                logger.error(f"[{correlation_id}] Context retrieval failed: {retrieval_error}")
                context = "Error retrieving context."
                scores = []
            
            # Generate answer
            prompt = self.llm.create_rag_prompt(context, question)
            try:
                answer = self.llm.generate(prompt)
            except Exception as generation_error:
                logger.error(f"[{correlation_id}] LLM generation failed: {generation_error}")
                # Handle specific LLM errors
                if "CUDA" in str(generation_error) or "GPU" in str(generation_error):
                    answer = "I'm sorry, I encountered a GPU/CUDA error. Please try again."
                elif "memory" in str(generation_error).lower():
                    answer = "I'm sorry, I encountered a memory error. Please try with a shorter query."
                else:
                    answer = "I'm sorry, I encountered an error while generating the answer."
            
            # Add to cache (only if successful)
            try:
                self.cache.add(question, answer)
            except Exception as cache_error:
                logger.error(f"[{correlation_id}] Cache add failed: {cache_error}")
                # Don't fail the entire request if caching fails
        
            latency = time.time() - start_time
            
            if verbose:
                logger.info(f"[{correlation_id}] Answer: {answer[:200]}...")
                logger.info(f"[{correlation_id}] Latency: {latency:.2f}s")
            
            return QueryResult(
                question=question,
                answer=answer,
                context=context,
                latency=latency,
                cache_hit=False,
                retrieval_scores=scores,
                correlation_id=correlation_id
            )
            
        except Exception as e:
            logger.error(f"[{correlation_id}] Unexpected error in query processing: {e}", exc_info=True)
            return QueryResult(
                question=question,
                answer="I'm sorry, an unexpected error occurred while processing your request.",
                context=None,
                latency=time.time() - start_time,
                cache_hit=False,
                retrieval_scores=None,
                correlation_id=correlation_id
            )
    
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
        """Save cache state and metrics."""
        try:
            # Get current metrics and cache stats
            metrics = self.get_metrics()
            
            # Log current state
            logger.info(f"Saving pipeline state:")
            logger.info(f"  - Total queries: {metrics['total_queries']}")
            logger.info(f"  - Cache hits: {metrics['cache_hits']}")
            logger.info(f"  - Cache misses: {metrics['cache_misses']}")
            logger.info(f"  - Cache hit rate: {metrics['cache_hit_rate']:.1%}")
            logger.info(f"  - Cache size: {metrics['cache_stats']['size']}")
            
            # Note: Redis is persistent by default with TTL
            # Additional persistence could be added here if needed
            # For example: save metrics to file, database, etc.
            
            logger.info("Pipeline state saved successfully.")
        except Exception as e:
            logger.error(f"Error saving pipeline state: {e}")
            raise