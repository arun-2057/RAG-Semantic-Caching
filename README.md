# Domain-Specific RAG with Semantic Caching

A production-ready Retrieval-Augmented Generation (RAG) system that answers questions about **"The Adventures of Sherlock Holmes"** using a local **TinyLlama** model with **semantic caching** to reduce repeated LLM work.

## Key Features

- **Redis Semantic Cache**: Stores query/answer pairs and reuses answers when a new query is semantically similar enough (embedding cosine similarity, threshold in `src/config.py`). Cache entries use a TTL.
- **FAISS Vector Search**: Fast similarity search over text chunks.
- **Token-Aware Chunking**: Chunk sizing for the Sherlock Holmes corpus (token-aware when available).
- **Configurable Quantization**: Optional 4-bit quantization via `USE_4BIT` (only applied when CUDA is available; otherwise the model loads in full precision).
- **Evaluation**: Evaluation utilities with metrics saved under `docs/`.
- **Gradio Interface**: Interactive web demo (Chat UI).

## Performance Metrics

The project reports cache hit rate and latency via the running pipeline/UI.
(Exact values depend on environment and workload.)

## 🚀 Quick Start

### Manual setup
```bash
python -m venv venv
source venv/bin/activate   # or venv\\Scripts\\activate on Windows
pip install -r requirements.txt
python run.py setup        # Downloads corpus and builds vector index
```

### Launch the app
```bash
python run.py app
```

Open **http://localhost:7860** in your browser.

### Run evaluation
```bash
python run.py evaluate
```

Results are saved to `docs/evaluation_results.json`.

## 📁 Project Structure

```
.
├── src/
│   ├── config.py            # Central configuration
│   ├── types.py             # Type definitions
│   ├── data_loader.py       # Corpus download & chunking
│   ├── embedding.py         # Embedding model wrapper
│   ├── vector_store.py      # FAISS index management
│   ├── redis_cache.py       # Redis semantic cache (TTL + cosine similarity)
│   ├── llm_interface.py     # TinyLlama inference wrapper (optional 4-bit)
│   ├── rag_pipeline.py      # Main orchestration (retrieval + caching + generation)
│   └── evaluation.py        # Evaluation utilities
├── app.py                   # Gradio UI
├── run.py                   # Entry point for setup/eval/app
└── requirements.txt
```

## 🔧 Customization

All key settings are in `src/config.py`, including:

- **Corpus / data paths**
  - `CORPUS_URL`, `CORPUS_FILENAME`
- **Chunking**
  - `CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS`
- **Embeddings**
  - `EMBEDDING_MODEL_NAME`
- **FAISS index**
  - `INDEX_PATH`, `CHUNKS_PATH`
- **Semantic cache**
  - `CACHE_SIMILARITY_THRESHOLD`
  - `CACHE_TTL_SECONDS`
  - Redis connection:
    - `REDIS_HOST`, `REDIS_PORT` (via environment variables)
- **LLM**
  - `LLM_MODEL_NAME`
  - `USE_4BIT` (CUDA-dependent)

## 📝 License
MIT
