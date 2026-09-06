# app/services/rag_chain.py
"""
FAQ-tuned RAG chain, matched to md_loader.MDProcessor's output contract:

  FAQ chunk (chunk_type='faq_qa'):
      text     = the QUESTION (what the store embedded)
      metadata = {question, answer, legal_citation, source, chunk_index, ...}

  Fallback chunk (chunk_type='text_chunk'):
      text     = cleaned document content
      metadata = {source, chunk_index, ...}

Design:
  - Retrieval compares the query against indexed QUESTIONS -> no Q<->A
    asymmetry in the embedding space.
  - One dense query per request, zero LLM calls before generation.
  - legal_citation never reaches the LLM: it is re-attached to the final
    answer deterministically (per md_loader.extract_source_citation's intent).
"""

import asyncio
import hashlib
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import httpx

from app.config import get_settings
from app.core.logging import get_logger
from app.core.prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE, FALLBACK_NO_CONTEXT
from app.services.vector_store import get_vector_store
from app.services.gemini import gemini_generate

logger = get_logger(__name__)

QUERY_LOG_PATH = Path("./data/query_log.jsonl")

CITATION_FOOTER_LABEL = "Źródła:"  # adjust to your UI language


@dataclass
class RetrievalResult:
    context: str
    sources: List[Dict]
    retrieval_time: Optional[float] = None


class RAGChain:
    def __init__(self):
        self.settings = get_settings()
        self.store = get_vector_store()

        # IMPORTANT: assumes the store returns DISTANCES (lower = closer).
        # If it returns similarity (higher = closer), invert the comparison in
        # retrieve() — an inverted filter is a classic cause of "exact match only".
        self.relevance_threshold = getattr(self.settings, "relevance_threshold", 0.5)

        logger.info("rag_chain_initialized",
                    threshold=self.relevance_threshold)

    # ---------- retrieval ----------

    async def _query_store(self, q: str, top_k: int) -> List[Dict]:
        # store.query() is sync (embedding inference) — don't block the event loop
        return await asyncio.to_thread(self.store.query, q, top_k=top_k)

    @staticmethod
    def _normalize_hit(h: Dict) -> Dict:
        """Tolerate stores that nest metadata or flatten it into the hit."""
        md = h.get("metadata") or {}
        if not md and ("question" in h or "answer" in h):
            md = h
        text = h.get("text") or md.get("text") or ""
        # Dedup key: loader-assigned id when available (faq_<hash> /
        # <stem>_chunk_<i>), else content hash.
        key = (h.get("id") or md.get("id")
               or hashlib.sha1(text.encode("utf-8")).hexdigest()[:12])
        return {
            "key": key,
            "chunk_type": md.get("chunk_type", "text_chunk"),
            "text": text,
            "question": md.get("question"),
            "answer": md.get("answer"),
            "legal_citation": md.get("legal_citation"),
            "source": md.get("source") or h.get("source") or "Unknown",
            "chunk_index": md.get("chunk_index"),
            "distance": float(h.get("distance", 1.0)),
        }

    async def retrieve(self, query: str, top_k: Optional[int] = None) -> RetrievalResult:
        """Single dense retrieval over the question index."""
        t0 = time.time()
        top_k = top_k or self.settings.top_k
        fetch_k = max(top_k, 10)

        hits = await self._query_store(query, fetch_k)

        # guard against duplicate ids from the store (last write wins on lower distance)
        best: Dict[str, Dict] = {}
        for h in hits:
            hit = self._normalize_hit(h)
            prev = best.get(hit["key"])
            if prev is None or hit["distance"] < prev["distance"]:
                best[hit["key"]] = hit

        ranked = sorted(best.values(), key=lambda x: x["distance"])
        relevant = [h for h in ranked if h["distance"] <= self.relevance_threshold][:top_k]

        logger.info("retrieval_hits",
                    query=query,
                    n_candidates=len(best),
                    distances=[round(h["distance"], 3) for h in ranked[:top_k]],
                    matched=[(h["question"] or h["text"])[:80] for h in relevant])

        return RetrievalResult(
            context=self._format_context(relevant),
            sources=relevant,
            retrieval_time=round(time.time() - t0, 3),
        )

    def _format_context(self, hits: List[Dict]) -> str:
        blocks = []
        for h in hits:
            if h["chunk_type"] == "faq_qa" and h["answer"]:
                blocks.append(f"[FAQ | {h['source']}]\nQ: {h['question']}\nA: {h['answer']}")
            else:
                loc = f", chunk {h['chunk_index']}" if h["chunk_index"] is not None else ""
                blocks.append(f"[Document | {h['source']}{loc}]\n{h['text']}")
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def _format_history(history: List[Dict]) -> str:
        if not history:
            return "(none)"
        return "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])

    def _citations_footer(self, sources: List[Dict]) -> Optional[str]:
        """Deterministic citation line from metadata — the LLM is never asked
        to reproduce article numbers."""
        parts, seen = [], set()
        for s in sources:
            c = s.get("legal_citation")
            if c and c not in seen:
                seen.add(c)
                parts.append(f"{c} ({s['source']})")
        if not parts:
            return None
        return f"{CITATION_FOOTER_LABEL} " + "; ".join(parts)

    # ---------- generation ----------

    async def _call_ollama(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        for attempt in range(3):
            try:
                payload = {
                    "model": self.settings.ollama_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "options": {
                        "temperature": self.settings.llm_temperature,
                        "num_predict": 1024,
                    },
                }
                async with httpx.AsyncClient(timeout=120) as client:
                    resp = await client.post(
                        f"{self.settings.ollama_base_url}/api/chat", json=payload
                    )
                    resp.raise_for_status()
                    answer = self._clean_llm_response(resp.json()["message"]["content"])
                if answer and len(answer) > 10:
                    return answer
            except Exception as e:
                logger.warning("ollama_call_failed", attempt=attempt + 1, error=str(e))
                if attempt < 2:
                    await asyncio.sleep(1 + attempt)
        logger.error("ollama_all_retries_failed")
        return None

    @staticmethod
    def _clean_llm_response(text: str) -> str:
        # No bracket stripping (context contains [FAQ | ...] markers the model
        # legitimately echoes) and no whitespace collapsing (markdown survives).
        text = re.sub(r"<\|.*?\|>", "", text, flags=re.DOTALL)
        text = re.sub(r"^\s*assistant\s*[:：]?\s*", "", text, flags=re.IGNORECASE)
        return text.strip()

    def _log_query(self, query: str, answer: str, sources: List[Dict],
                   latency_s: float, engine: str) -> None:
        try:
            QUERY_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "query": query,
                "answer": answer[:4000],  # enough to mine an eval set later
                "sources": [{"source": s["source"], "question": s["question"],
                             "legal_citation": s["legal_citation"]}
                            for s in sources[:5]],
                "n_sources": len(sources),
                "engine": engine,
                "latency_s": round(latency_s, 2),
                "params": {"threshold": self.relevance_threshold,
                           "top_k": self.settings.top_k},
            }
            with open(QUERY_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.exception("query_log_write_failed", error=str(e))

    async def generate(self, query: str,
                       chat_history: Optional[List[Dict]] = None) -> Dict:
        start = time.time()
        chat_history = chat_history or []

        # Step 1: retrieve
        result = await self.retrieve(query)
        if not result.context:
            logger.info("rag_no_context", query=query)
            return {
                "answer": FALLBACK_NO_CONTEXT,
                "sources": [],
                "engine": "none",
                "metadata": {"latency_s": round(time.time() - start, 2)},
            }

        # Step 2: prompt — original wording, Q/A context
        user_prompt = USER_PROMPT_TEMPLATE.format(
            context=result.context,
            chat_history=self._format_history(chat_history),
            question=query,
        )

        # Step 3: generate; engine label reflects what actually produced the answer
        engine, answer = "fallback", FALLBACK_NO_CONTEXT
        if self.settings.llm_provider == "gemini":
            try:
                out = await gemini_generate(user_prompt)
            except Exception as e:
                logger.error("gemini_error", error=str(e))
                out = None
            if out and out != FALLBACK_NO_CONTEXT:
                answer, engine = out, "gemini"
        else:
            out = await self._call_ollama(SYSTEM_PROMPT, user_prompt)
            if out:
                answer, engine = out, "local-ollama"

        # Step 4: re-attach citations deterministically (never on fallback)
        if engine in ("gemini", "local-ollama"):
            footer = self._citations_footer(result.sources)
            if footer and footer not in answer:
                answer = f"{answer}\n\n{footer}"

        # Step 5: log + return
        latency = time.time() - start
        self._log_query(query=query, answer=answer, sources=result.sources,
                        latency_s=latency, engine=engine)
        logger.info("rag_generated", query=query[:100], engine=engine,
                    n_sources=len(result.sources), latency=round(latency, 2))

        sources_out = []
        for s in result.sources:
            if s["chunk_type"] == "faq_qa":
                sources_out.append({"type": "faq", "source": s["source"],
                                    "question": s["question"],
                                    "legal_citation": s["legal_citation"],
                                    "snippet": (s["answer"] or "")[:200]})
            else:
                sources_out.append({"type": "text_chunk", "source": s["source"],
                                    "chunk_index": s["chunk_index"],
                                    "snippet": (s["text"] or "")[:200]})

        return {
            "answer": answer,
            "engine": engine,
            "sources": sources_out,
            "metadata": {"retrieval_time_s": result.retrieval_time,
                         "latency_s": round(latency, 2),
                         "n_sources": len(result.sources)},
        }