"""Post-rebuild smoke test: one known FAQ question + one deleted question."""
import asyncio
import sys
from app.services.rag_chain import RAGChain

QUESTIONS = sys.argv[1:] or ["What is MOS?"]

async def main():
    chain = RAGChain()
    for q in QUESTIONS:
        r = await chain.generate(q, [])
        print(f"\nQ: {q}")
        print(f"ENGINE:  {r.get('engine')}")
        print(f"SOURCES: {[s['source'] for s in r['sources']]}")
        print(f"WER:  {r['answer'][:200]}")

asyncio.run(main())
