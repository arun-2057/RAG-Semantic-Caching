"""Redis-based semantic cache with TTL and persistence."""

import logging
import time
import numpy as np
import redis
import uuid
from typing import Optional, Dict, Any, List
from sklearn.metrics.pairwise import cosine_similarity

from src.embedding import EmbeddingModel
from src.config import REDIS_HOST, REDIS_PORT, CACHE_SIMILARITY_THRESHOLD, CACHE_TTL_SECONDS

# Remove global setup_logging to avoid side effects
logger = logging.getLogger(__name__)


class RedisSemanticCache:
    """Redis-backed cache that matches queries via embedding similarity."""

    def __init__(self, embedding_model: EmbeddingModel,
                 redis_host: str = REDIS_HOST,
                 redis_port: str = REDIS_PORT,
                 similarity_threshold: float = CACHE_SIMILARITY_THRESHOLD,
                 ttl_seconds: int = CACHE_TTL_SECONDS,
                 max_cache_size: int = 1000):  # Limit cache size for scalability
        self.embedding_model = embedding_model
        self.threshold = similarity_threshold
        self.ttl = ttl_seconds
        self.max_cache_size = max_cache_size
        self.redis_client = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)

        # Test connection
        try:
            self.redis_client.ping()
            logger.info("Connected to Redis successfully.")
        except redis.ConnectionError as e:
            logger.error(f"Redis connection failed: {e}")
            raise

    def _vector_to_bytes(self, vector: np.ndarray) -> str:
        """Convert embedding to hex string for Redis storage."""
        return vector.astype(np.float32).tobytes().hex()

    def _bytes_to_vector(self, hex_str: str) -> np.ndarray:
        """Convert Redis hex string back to numpy array."""
        return np.frombuffer(bytes.fromhex(hex_str), dtype=np.float32)

    def _get_lru_keys(self) -> List[str]:
        """Get LRU-ordered cache keys, limited by max_cache_size."""
        try:
            # Get all cache keys and sort by timestamp (newest first)
            cache_keys = list(self.redis_client.scan_iter(match="cache:*", count=self.max_cache_size))
            if not cache_keys:
                return []

            # Get timestamps for all keys and sort by recency
            pipe = self.redis_client.pipeline()
            for key in cache_keys:
                pipe.hget(key, "timestamp")
            timestamps = pipe.execute()

            # Filter out invalid entries and sort by timestamp (newest first)
            valid_keys = []
            for i, (key, timestamp) in enumerate(zip(cache_keys, timestamps)):
                if timestamp is not None:
                    try:
                        timestamp_float = float(timestamp)
                        valid_keys.append((key, timestamp_float))
                    except ValueError:
                        logger.debug(f"Invalid timestamp for key {key}, skipping")
                        continue

            # Sort by timestamp (newest first) and return keys
            valid_keys.sort(key=lambda x: x[1], reverse=True)
            return [key for key, _ in valid_keys[:self.max_cache_size]]
        except Exception as e:
            logger.warning(f"Error getting LRU keys: {e}, falling back to basic scan")
            # Fallback: scan with limited count
            return list(self.redis_client.scan_iter(match="cache:*", count=self.max_cache_size))

    def check(self, query: str) -> Optional[str]:
        """Check if a semantically similar query is cached."""
        query_vector = self.embedding_model.encode(query)[0]

        # Use LRU-ordered keys instead of scanning all keys
        cache_keys = self._get_lru_keys()
        if not cache_keys:
            logger.info("Cache MISS (empty).")
            return None

        pipe = self.redis_client.pipeline()
        for key in cache_keys:
            pipe.hgetall(key)
        all_data = pipe.execute()

        cached_embeddings: List[np.ndarray] = []
        cached_answers: List[str] = []
        for data in all_data:
            if "embedding" not in data:
                continue
            try:
                emb = self._bytes_to_vector(data["embedding"])
                ans = data["answer"]
                cached_embeddings.append(emb)
                cached_answers.append(ans)
            except (ValueError, KeyError) as e:
                logger.debug(f"Invalid cache entry skipped: {e}")
                continue

        if not cached_embeddings:
            logger.info("Cache MISS.")
            return None

        # Compute similarities and find best match
        sims = cosine_similarity(np.array([query_vector]), np.array(cached_embeddings))[0]
        max_idx = np.argmax(sims)
        max_sim = sims[max_idx]

        if max_sim >= self.threshold:
            logger.info(f"Cache HIT! Similarity: {max_sim:.3f}")
            return cached_answers[max_idx]

        logger.info("Cache MISS.")
        return None

    def add(self, query: str, answer: str):
        """Add a query-answer pair to Redis."""
        query_vector = self.embedding_model.encode(query)[0]
        # Deterministic unique key based on query
        key = f"cache:{uuid.uuid5(uuid.NAMESPACE_DNS, query.encode('utf-8')).hex[:16]}"

        mapping = {
            "embedding": self._vector_to_bytes(query_vector),
            "answer": answer,
            "query_text": query,
            "timestamp": str(time.time())
        }

        pipe = self.redis_client.pipeline()
        pipe.hset(key, mapping=mapping)
        pipe.expire(key, self.ttl)
        pipe.execute()

        logger.info(f"Added to Redis cache. Key: {key}")

    def clear(self):
        """Clear all cache entries."""
        pipe = self.redis_client.pipeline()
        for key in self.redis_client.scan_iter(match="cache:*", count=100):
            pipe.delete(key)
        pipe.execute()
        logger.info("Redis cache cleared.")

    def get_stats(self) -> Dict[str, Any]:
        """Return cache statistics."""
        keys = list(self.redis_client.scan_iter(match="cache:*", count=0))
        return {
            "size": len(keys),
            "threshold": self.threshold,
            "ttl_seconds": self.ttl,
            "max_cache_size": self.max_cache_size,
            "backend": "Redis"
        }
