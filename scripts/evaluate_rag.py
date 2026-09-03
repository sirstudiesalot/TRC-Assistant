#!/usr/bin/env python3
"""Evaluate retrieval quality against a small golden question set.

Usage: python scripts/evaluate_rag.py
Edit TEST_CASES below with questions relevant to your PDFs.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.logging import setup_logging       # noqa: E402
from app.services.rag_chain import RAGChain      # noqa: E402
from app.services.vector_store import get_vector_store  # noqa: E402

TEST_CASES = [
    {
        "query": "What destinations do you offer packages to?",
        "expect_keywords": [],  # e.g. ["bali", "paris"]
    },
    {
        "query": "How do I cancel a booking?",
        "expect_keywords": ["cancel"],
    },
]


async def main() -> None:
    setup_logging()
    store = get_vector_store()
    print(f"Vector store contains {store.count()} chunks.\n")

    if store.count() == 0:
        print("Nothing ingested yet — run scripts/ingest_pdfs.py first.")
        return

    chain = RAGChain()
    passed = 0
    for case in TEST_CASES:
        answer, sources = await chain.generate(case["query"], [])
        sources_found = bool(sources)
        keywords_ok = all(
            kw in answer.lower() for kw in case["expect_keywords"]
        ) if case["expect_keywords"] else sources_found

        status = "PASS" if (sources_found and keywords_ok) else "FAIL"
        passed += status == "PASS"
        print(f"[{status}] Q: {case['query']}")
        print(f"       Sources: {[s['source'] for s in sources]}")
        print(f"       A: {answer[:200]}...\n")

    print(f"Score: {passed}/{len(TEST_CASES)}")


if __name__ == "__main__":
    asyncio.run(main())
