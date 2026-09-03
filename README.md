# TRC Assistant

RAG-based legal assistant for Polish immigration law (Act on Foreigners).

## Stack
FastAPI · Ollama (llama3.1:8b) · ChromaDB · sentence-transformers · Docker · Cloudflare Tunnel

## Run
1. `cp .env.example .env` — set a real API key
2. Have Ollama running on the host: `ollama pull llama3.1:8b`
3. `docker compose up -d --build`
4. Ingest PDFs: put PDFs in `data/raw_pdfs/`, then
   `docker compose run --rm api scripts/ingest_pdfs.py`
5. Health: `GET /api/v1/health` · Chat: `POST /api/v1/chat` (header `X-API-Key`)
