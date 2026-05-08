"""Embedding model wrapper using Sentence Transformers."""

import logging
import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL_NAME, setup_logging

setup_logging()
logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Wrapper for sentence-transformers models."""
    
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        logger.info(f"Embedding dimension: {self.dimension}")
    
    def encode(self, texts: Union[str, List[str]], show_progress: bool = False) -> np.ndarray:
        """Encode text(s) to normalized embeddings."""
        if isinstance(texts, str):
            texts = [texts]
        embeddings = self.model.encode(
            texts,
            show_progress_bar=show_progress,
            normalize_embeddings=True
        )
        return embeddings