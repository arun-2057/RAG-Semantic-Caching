"""
Simplified evaluation with BLEU score (auto-downloads NLTK data).
"""

import json
import logging
from typing import List, Dict, Any
from pathlib import Path

from src.rag_pipeline import RAGPipeline
from src.types import EvaluationResult
from src.config import DOCS_DIR, setup_logging
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="nltk")

setup_logging()
logger = logging.getLogger(__name__)


class RAGEvaluator:
    """Evaluate RAG pipeline with ground truth dataset."""
    
    def __init__(self, rag_pipeline: RAGPipeline):
        self.rag = rag_pipeline
    
    def create_test_dataset(self) -> List[Dict[str, str]]:
        """Create a ground truth dataset for Sherlock Holmes."""
        return [
            {
                "question": "Who is Sherlock Holmes' partner?",
                "ground_truth": "Dr. John Watson is Sherlock Holmes' partner and roommate."
            },
            {
                "question": "Where does Sherlock Holmes live?",
                "ground_truth": "Sherlock Holmes lives at 221B Baker Street in London."
            },
            {
                "question": "What is the title of the first Sherlock Holmes story?",
                "ground_truth": "The first Sherlock Holmes story is 'A Study in Scarlet'."
            },
            {
                "question": "Who is Irene Adler?",
                "ground_truth": "Irene Adler is an opera singer and adventuress who outsmarts Holmes in 'A Scandal in Bohemia'. Holmes refers to her as 'the woman'."
            },
            {
                "question": "What is Sherlock Holmes' profession?",
                "ground_truth": "Sherlock Holmes is a consulting detective."
            },
            {
                "question": "Who is Mrs. Hudson?",
                "ground_truth": "Mrs. Hudson is the landlady of 221B Baker Street."
            },
            {
                "question": "What is the name of Sherlock Holmes' brother?",
                "ground_truth": "Sherlock Holmes' brother is Mycroft Holmes, who works for the British government."
            },
            {
                "question": "What instrument does Sherlock Holmes play?",
                "ground_truth": "Sherlock Holmes plays the violin."
            },
        ]
    
    def compute_bleu(self, reference: str, candidate: str) -> float:
        """Compute BLEU-1 score with NLTK auto-download fallback."""
        try:
            import nltk
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                logger.info("Downloading NLTK 'punkt' tokenizer...")
                nltk.download('punkt', quiet=True)
            from nltk.translate.bleu_score import sentence_bleu
            ref_tokens = reference.lower().split()
            cand_tokens = candidate.lower().split()
            return float(sentence_bleu([ref_tokens], cand_tokens, weights=(1.0, 0.0, 0.0, 0.0)))
        except Exception as e:
            logger.warning(f"NLTK BLEU failed ({e}), using simple word overlap.")
            # Fallback: word overlap ratio
            ref_words = set(reference.lower().split())
            cand_words = set(candidate.lower().split())
            if not cand_words:
                return 0.0
            return len(ref_words & cand_words) / len(cand_words)
    
    def run_evaluation(self, k: int = 3) -> Dict[str, Any]:
        """Run manual evaluation and save results."""
        logger.info("Starting manual evaluation...")
        test_cases = self.create_test_dataset()
        results: List[EvaluationResult] = []
        
        for case in test_cases:
            logger.info(f"Question: {case['question']}")
            result = self.rag.query(case["question"], k=k, verbose=False)
            
            bleu = self.compute_bleu(case["ground_truth"], result["answer"])
            
            eval_item = EvaluationResult(
                question=case["question"],
                answer=result["answer"],
                ground_truth=case["ground_truth"],
                latency=result["latency"],
                cache_hit=result["cache_hit"],
                bleu_score=bleu
            )
            results.append(eval_item)
            logger.info(f"  Answer: {result['answer'][:100]}...")
            logger.info(f"  BLEU-1: {bleu:.3f} | Latency: {result['latency']:.2f}s")
        
        # Save results
        output_path = DOCS_DIR / "evaluation_results.json"
        with open(output_path, "w") as f:
            json.dump([r.__dict__ if hasattr(r, '__dict__') else vars(r) for r in results], f, indent=2)
        logger.info(f"Evaluation results saved to {output_path}")
        
        # Summary
        avg_bleu = sum(r["bleu_score"] for r in results) / len(results)
        avg_latency = sum(r["latency"] for r in results) / len(results)
        cache_hits = sum(1 for r in results if r["cache_hit"])
        
        summary = {
            "num_examples": len(results),
            "avg_bleu_score": avg_bleu,
            "avg_latency": avg_latency,
            "cache_hits": cache_hits,
            "cache_hit_rate": cache_hits / len(results)
        }
        logger.info("Evaluation Summary:")
        for key, value in summary.items():
            logger.info(f"  {key}: {value}")
        
        return summary