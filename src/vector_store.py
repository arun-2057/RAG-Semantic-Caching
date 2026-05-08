"""FAISS vector store management."""

import logging
import pickle
from pathlib import Path
from typing import List, Tuple, Optional
import faiss
import numpy as np

from src.embedding import EmbeddingModel
from src.config import INDEX_PATH, CHUNKS_PATH

# Remove global setup_logging to avoid side effects
logger = logging.getLogger(__name__)


class VectorStore:
    """FAISS index wrapper for efficient similarity search.
    
    Uses inner product (IP) with normalized embeddings to compute cosine similarity.
    Embeddings are explicitly normalized to unit norm to ensure IP equals cosine similarity.
    """
    
    def __init__(self, embedding_model: EmbeddingModel, 
                 index_path: Optional[Path] = None):
        self.embedding_model = embedding_model
        self.index_path = index_path or INDEX_PATH
        self.index: Optional[faiss.Index] = None
        self.chunks: Optional[List[str]] = None
    
    def build_index(self, chunks: List[str], save: bool = True):
        """Create FAISS index from text chunks.
        
        Uses inner product (IP) with normalized embeddings to compute cosine similarity.
        Embeddings are explicitly normalized to unit norm to ensure IP equals cosine similarity.
        """
        logger.info(f"Encoding {len(chunks)} chunks...")
        try:
            embeddings = self.embedding_model.encode(chunks, show_progress=True)
        except KeyboardInterrupt:
            logger.warning("Encoding interrupted by user.")
            raise
        
        # Explicitly normalize embeddings to unit norm for cosine similarity
        # This ensures that inner product (IP) equals cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-8)  # Add small epsilon to prevent division by zero
        
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        self.index.add(embeddings.astype('float32'))
        self.chunks = chunks
        
        if save:
            self.save()
        logger.info(f"Index built with {self.index.ntotal} vectors.")
    
    def save(self):
        """Save index and chunks to disk."""
        self.index_path.parent.mkdir(exist_ok=True, parents=True)
        faiss.write_index(self.index, str(self.index_path))
        with open(CHUNKS_PATH, "wb") as f:
            pickle.dump(self.chunks, f)
        logger.info(f"Saved index to {self.index_path}")
    
    def load(self):
        """Load index and chunks from disk."""
        if not self.index_path.exists():
            raise FileNotFoundError(f"Index file not found: {self.index_path}")
        
        self.index = faiss.read_index(str(self.index_path))
        with open(CHUNKS_PATH, "rb") as f:
            self.chunks = pickle.load(f)
        logger.info(f"Loaded index with {self.index.ntotal} vectors.")
    
    def search(self, query: str, k: int = 3) -> Tuple[List[str], List[float]]:
        """Search for most similar chunks.
        
        Returns cosine similarity scores (range: [-1, 1]).
        Higher scores indicate more similar chunks.
        """
        if self.index is None:
            self.load()
        
        query_embedding = self.embedding_model.encode(query)
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        
        # Normalize query embedding for cosine similarity
        query_norm = np.linalg.norm(query_embedding, axis=1, keepdims=True)
        query_embedding = query_embedding / (query_norm + 1e-8)
        
        scores, indices = self.index.search(query_embedding, k)
        
        retrieved_chunks = [self.chunks[idx] for idx in indices[0]]
        retrieved_scores = scores[0].tolist()
        
        return retrieved_chunks, retrieved_scores