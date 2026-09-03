# Travel Sales RAG

Production-grade Retrieval-Augmented Generation chatbot for travel sales inquiries.
100% free & self-hosted: Ollama (LLM) + ChromaDB (vectors) + Sentence-Transformers.

## Quick Start

```bash
cp .env.example .env         # edit API_KEY
mkdir -p data/raw_pdfs && cp your-brochures.pdf data/raw_pdfs/

# Ingest documents
docker compose run --rm api python scripts/ingest_pdfs.py

# Start everything
docker compose up -d --build
