"""End-to-end test — requires Ollama running & documents ingested.

Run with: pytest tests/integration/test_rag_e2e.py -m e2e
"""
import pytest

from app.services.rag_chain import RAGChain
from app.services.vector_store import get_vector_store

pytestmark = pytest.mark.skipif(
    "RUN_E2E" not in __import__("os").environ,
    reason="Set RUN_E2E=1 to run E2E tests",
)


@pytest.mark.asyncio
async def test_real_rag_pipeline():
    assert get_vector_store().count() > 0, "Ingest documents first"
    chain = RAGChain()
    result = await chain.generate("What travel packages are available?", [])
    assert len(result["answer"]) > 10
