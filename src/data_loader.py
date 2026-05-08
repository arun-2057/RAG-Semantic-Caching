"""
Data loading and chunking utilities.
Performs EDA and token-aware chunking (tiktoken optional).
"""

import re
import pickle
import requests
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd
import matplotlib.pyplot as plt
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    DATA_DIR, DOCS_DIR, CORPUS_URL, CORPUS_FILENAME,
    CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS, CHUNKS_PATH, setup_logging
)

setup_logging()
logger = logging.getLogger(__name__)


class DataLoader:
    """Handles corpus acquisition, EDA, and chunking."""
    
    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or DATA_DIR
        self.data_dir.mkdir(exist_ok=True)
        
        # Try to import tiktoken for token-aware splitting
        self.use_tiktoken = False
        try:
            import tiktoken
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
            self.use_tiktoken = True
            logger.info("Using tiktoken for token-aware chunking")
        except ImportError:
            logger.info("tiktoken not available; falling back to character-based chunking")
            self.tokenizer = None
    
    def download_sherlock(self) -> Path:
        """Download The Adventures of Sherlock Holmes from Project Gutenberg."""
        filepath = self.data_dir / CORPUS_FILENAME
        
        if not filepath.exists():
            logger.info(f"Downloading Sherlock Holmes from {CORPUS_URL}...")
            response = requests.get(CORPUS_URL, timeout=30)
            response.raise_for_status()
            filepath.write_text(response.text, encoding="utf-8")
            logger.info(f"Downloaded to {filepath}")
        else:
            logger.info(f"File already exists at {filepath}")
        return filepath
    
    def load_text(self, filepath: Path) -> str:
        """Load raw text from file."""
        return filepath.read_text(encoding="utf-8")
    
    def clean_gutenberg_text(self, text: str) -> str:
        """Remove Project Gutenberg header/footer boilerplate."""
        start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
        end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"
        
        start_idx = text.find(start_marker)
        if start_idx != -1:
            text = text[start_idx + len(start_marker):]
        
        end_idx = text.find(end_marker)
        if end_idx != -1:
            text = text[:end_idx]
        
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()
    
    def perform_eda(self, text: str, save_plot: bool = True) -> Dict[str, Any]:
        """Analyze paragraph lengths and optionally plot histogram."""
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]
        word_counts = [len(p.split()) for p in paragraphs]
        
        df = pd.DataFrame({"paragraph": paragraphs, "word_count": word_counts})
        stats = {
            "total_paragraphs": len(paragraphs),
            "mean_words": float(df["word_count"].mean()),
            "median_words": float(df["word_count"].median()),
            "std_words": float(df["word_count"].std()),
            "p75_words": float(df["word_count"].quantile(0.75)),
            "p90_words": float(df["word_count"].quantile(0.90)),
            "p95_words": float(df["word_count"].quantile(0.95)),
            "recommended_chunk_size": int(df["word_count"].quantile(0.75))
        }
        
        logger.info("Corpus EDA Statistics:")
        for key, value in stats.items():
            logger.info(f"  {key}: {value}")
        
        if save_plot:
            DOCS_DIR.mkdir(exist_ok=True)
            plt.figure(figsize=(10, 6))
            plt.hist(df["word_count"], bins=50, alpha=0.7, color='blue', edgecolor='black')
            plt.axvline(stats["recommended_chunk_size"], color='red', linestyle='--',
                       label=f'Recommended: {stats["recommended_chunk_size"]}')
            plt.xlabel("Words per Paragraph")
            plt.ylabel("Frequency")
            plt.title("Paragraph Length Distribution - Sherlock Holmes")
            plt.legend()
            plt.grid(alpha=0.3)
            plot_path = DOCS_DIR / "eda_paragraph_lengths.png"
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            logger.info(f"Plot saved to {plot_path}")
        
        return stats
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks using token-aware or character splitting.
        """
        if self.use_tiktoken:
            # Token-aware splitting
            text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                encoding_name="cl100k_base",
                chunk_size=CHUNK_SIZE_TOKENS,
                chunk_overlap=CHUNK_OVERLAP_TOKENS,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
        else:
            # Character-based fallback: 1 token ≈ 4 chars
            chunk_size_chars = CHUNK_SIZE_TOKENS * 4
            chunk_overlap_chars = CHUNK_OVERLAP_TOKENS * 4
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size_chars,
                chunk_overlap=chunk_overlap_chars,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
        
        chunks = text_splitter.split_text(text)
        logger.info(f"Created {len(chunks)} chunks (token-aware: {self.use_tiktoken})")
        return chunks
    
    def save_chunks(self, chunks: List[str], filepath: Optional[Path] = None):
        """Save chunks to pickle file."""
        filepath = filepath or CHUNKS_PATH
        with open(filepath, "wb") as f:
            pickle.dump(chunks, f)
        logger.info(f"Saved {len(chunks)} chunks to {filepath}")
    
    def load_chunks(self, filepath: Optional[Path] = None) -> List[str]:
        """Load chunks from pickle file."""
        filepath = filepath or CHUNKS_PATH
        with open(filepath, "rb") as f:
            chunks = pickle.load(f)
        logger.info(f"Loaded {len(chunks)} chunks from {filepath}")
        return chunks