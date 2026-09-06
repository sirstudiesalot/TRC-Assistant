from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    ollama_base_url: str = "http://ollama:11434"
    ollama_model: str = "llama3.1:8b"
    llm_temperature: float = 0.2
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.6-flash"
    llm_provider: str = "local"  # "local" | "gemini"

    # Embeddings / Vector store
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_persist_dir: str = "/app/data/processed"
    chroma_collection: str = "travel_sales_kb"

    # Ingestion
    raw_pdf_dir: str = "/app/data/raw_pdfs"
    chunk_size: int = 800
    chunk_overlap: int = 150

    # Retrieval
    top_k: int = 5

    # Security
    api_key: str = "change-me-super-secret-key"
    rate_limit: str = "10/minute"

    # Logging
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
