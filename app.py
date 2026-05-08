"""Gradio web interface for the RAG system."""

import os
import logging
from pathlib import Path

# Set environment variables before imports
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Use proper package imports
import gradio as gr
from src.rag_pipeline import RAGPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

logger.info("Loading RAG pipeline... This may take a minute on first run.")
rag = RAGPipeline()


def respond(message: str, history: list) -> str:
    """Handler for Gradio ChatInterface."""
    try:
        result = rag.query(message, k=3, verbose=False)
        answer = result["answer"]
        
        latency = result["latency"]
        cache_status = "🎯 Cache Hit" if result["cache_hit"] else "🔄 Cache Miss"
        metrics = rag.get_metrics()
        
        # Format cache status consistently
        cache_size = metrics.get('cache_stats', {}).get('size', 0)
        cache_threshold = metrics.get('cache_stats', {}).get('threshold', 0.92)
        
        footer = f"\n\n---\n*{cache_status} | Latency: {latency:.2f}s | Cache Hit Rate: {metrics['cache_hit_rate']:.1%} | Cache Size: {cache_size}*"
        return answer + footer
    except Exception as e:
        logger.error(f"Error processing query: {e}", exc_info=True)
        return f"I'm sorry, an error occurred: {str(e)}"


def get_loading_message():
    """Get loading message for initial setup."""
    return "🚀 Loading RAG pipeline... This may take a moment on first run."


def create_interface():
    """Create the Gradio interface with loading state."""
    import gradio as gr
    
    # Create interface with loading state
    with gr.Blocks(title="Sherlock Holmes RAG Assistant") as demo:
        gr.Markdown("# 🕵️ Sherlock Holmes RAG Assistant")
        
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.ChatInterface(
                    fn=respond,
                    title="Chat",
                    description="Ask questions about 'The Adventures of Sherlock Holmes'. Answers are generated using a local LLM with semantic caching to reduce latency.",
                    examples=[
                        "Who is Sherlock Holmes' partner?",
                        "Where does Sherlock Holmes live?",
                        "What does Sherlock Holmes do for a living?",
                        "Tell me about Irene Adler.",
                        "Who is Mycroft Holmes?",
                    ],
                    cache_examples=False
                )
            
            with gr.Column(scale=1):
                gr.Markdown("## 📊 System Status")
                
                # Status display
                status_text = gr.Markdown("Initializing...")
                metrics_text = gr.Markdown("Loading metrics...")
                
                # Update status periodically
                def update_status():
                    try:
                        metrics = rag.get_metrics()
                        cache_size = metrics.get('cache_stats', {}).get('size', 0)
                        cache_threshold = metrics.get('cache_stats', {}).get('threshold', 0.92)
                        
                        status_text.update(f"✅ System Ready")
                        metrics_text.update(f"""
- **Cache Size**: {cache_size}
- **Cache Hit Rate**: {metrics['cache_hit_rate']:.1%}
- **Total Queries**: {metrics['total_queries']}
- **Cache Threshold**: {cache_threshold}
                        """)
                    except Exception as e:
                        status_text.update(f"❌ Error: {str(e)}")
                
                # Update status every 5 seconds
                demo.load(update_status, outputs=[status_text, metrics_text])
                demo.load(None, None, None, every=5)
    
    return demo


examples = [
    "Who is Sherlock Holmes' partner?",
    "Where does Sherlock Holmes live?",
    "What does Sherlock Holmes do for a living?",
    "Tell me about Irene Adler.",
    "Who is Mycroft Holmes?",
]

demo = gr.ChatInterface(
    fn=respond,
    title=" Sherlock Holmes RAG Assistant",
    description="Ask questions about 'The Adventures of Sherlock Holmes'. Answers are generated using a local LLM with semantic caching to reduce latency.",
    examples=examples,
    cache_examples=False
)

if __name__ == "__main__":
    # Create and launch the interface
    demo = create_interface()
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860)