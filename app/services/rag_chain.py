import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from app.config import get_settings
from app.core.logging import get_logger
from app.core.prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE, FALLBACK_NO_CONTEXT
from app.services.vector_store import get_vector_store

logger = get_logger(__name__)

# Cosine distance: lower = more similar. Hits above this are discarded.
RELEVANCE_THRESHOLD = 0.5

# Persistent query log (one JSON object per line)
QUERY_LOG_PATH = Path("./data/query_log.jsonl")


class RAGChain:
    def __init__(self):
        self.settings = get_settings()
        self.store = get_vector_store()

    def retrieve(self, query: str) -> tuple[str, list[dict]]:
        hits = self.store.query(query, top_k=self.settings.top_k)

        # DEBUG: log distances + pages + snippet starts for every retrieval
        logger.info(
            "retrieval_hits",
            query=query,
            distances=[round(h["distance"], 3) for h in hits],
            pages=[f"{h['source']}:p{h['page']}" for h in hits],
            snippets=[h["text"][:100].replace("\n", " ") for h in hits],
        )

        relevant = [h for h in hits if h["distance"] <= RELEVANCE_THRESHOLD]

        if not relevant:
            logger.warning("no_relevant_docs", query=query)
            return "", []

        context = "\n\n---\n\n".join(
            f"[Source: {h['source']}, page {h['page']}]\n{h['text']}"
            for h in relevant
        )
        return context, relevant

    def _format_history(self, history: list[dict]) -> str:
        if not history:
            return "(none)"
        return "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])

    async def _call_ollama(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.settings.ollama_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": self.settings.llm_temperature,
                "num_predict": 512,
            },
        }
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                f"{self.settings.ollama_base_url}/api/chat", json=payload
            )
            resp.raise_for_status()
            answer = resp.json()["message"]["content"].strip()

        # Strip reasoning artifacts and stray "assistant" prefix
        answer = re.sub(r"", "", answer, flags=re.DOTALL).strip()
        if answer.startswith("assistant"):
            answer = answer[len("assistant"):].strip()
        return answer

    def _log_query(self, query: str, answer: str, sources: list[dict],
                   latency_s: float) -> None:
        """Append one query to the JSONL log. Never raises."""
        try:
            QUERY_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(QUERY_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "query": query,
                    "answer": answer[:500],
                    "sources": [{"source": s["source"], "page": s["page"]}
                                for s in sources],
                    "latency_s": round(latency_s, 1),
                }, ensure_ascii=False) + "\n")
        except Exception:
            logger.exception("query_log_write_failed")

    async def generate(self, query: str, chat_history: list[dict]) -> dict:
        start_time = time.time()
        context, sources = self.retrieve(query)

        if not context:
            logger.info("rag_no_context", query=query)
            return {"answer": FALLBACK_NO_CONTEXT, "sources": []}

        user_prompt = USER_PROMPT_TEMPLATE.format(
            context=context,
            chat_history=self._format_history(chat_history),
            question=query,
        )
        answer = await self._call_ollama(SYSTEM_PROMPT, user_prompt)

        logger.info("rag_generated", query=query, n_sources=len(sources))
        self._log_query(query, answer, sources, time.time() - start_time)

        return {
            "answer": answer,
            "sources": [
                {"source": s["source"], "page": s["page"],
                 "snippet": s["text"][:200]}
                for s in sources
            ],
        }
