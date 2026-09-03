from functools import lru_cache

import chromadb

from app.config import get_settings
from app.services.embeddings import embed_query, embed_texts


@lru_cache
def get_vector_store() -> "VectorStore":
    return VectorStore()


class VectorStore:
    """ChromaDB wrapper — persistent, embedded, zero-cost."""

    def __init__(self):
        settings = get_settings()
        client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self.collection = client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, docs: list[str], metadatas: list[dict], ids: list[str]) -> None:
        if not docs:
            return
        self.collection.upsert(
            documents=docs,
            embeddings=embed_texts(docs),
            metadatas=metadatas,
            ids=ids,
        )

    def query(self, query: str, top_k: int = 5) -> list[dict]:
        """Return [{'text', 'source', 'page', 'distance'}]."""
        n = min(top_k, self.collection.count())
        if n == 0:
            return []
        result = self.collection.query(
            query_embeddings=[embed_query(query)],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        hits = []
        for doc, meta, dist in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            hits.append({
                "text": doc,
                "source": meta.get("source", "unknown"),
                "page": meta.get("page"),
                "distance": dist,
            })
        return hits

    def count(self) -> int:
        return self.collection.count()
