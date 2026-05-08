#!/usr/bin/env python3

import sys
import subprocess
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


def setup():
    """Run data download and index building."""
    logger.info("Running setup...")
    from src.data_loader import DataLoader
    from src.embedding import EmbeddingModel
    from src.vector_store import VectorStore
    
    loader = DataLoader()
    filepath = loader.download_sherlock()
    text = loader.load_text(filepath)
    text = loader.clean_gutenberg_text(text)
    loader.perform_eda(text, save_plot=True)
    chunks = loader.chunk_text(text)
    loader.save_chunks(chunks)
    
    emb_model = EmbeddingModel()
    vs = VectorStore(emb_model)
    vs.build_index(chunks, save=True)
    logger.info("Setup complete.")


def evaluate():
    """Run evaluation."""
    from src.rag_pipeline import RAGPipeline
    from src.evaluation import RAGEvaluator
    
    rag = RAGPipeline()
    evaluator = RAGEvaluator(rag)
    evaluator.run_evaluation()


def run_app():
    """Launch Gradio app."""
    subprocess.run([sys.executable, "app.py"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="RAG Semantic Cache Project")
    parser.add_argument("command", choices=["setup", "evaluate", "app"],
                        help="Command to execute")
    args = parser.parse_args()
    
    if args.command == "setup":
        setup()
    elif args.command == "evaluate":
        evaluate()
    elif args.command == "app":
        run_app()
    else:
        parser.print_help()