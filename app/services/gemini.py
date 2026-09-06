"""Google Gemini client for auxiliary LLM tasks."""
import httpx
from app.config import get_settings

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash:generateContent"


async def gemini_generate(prompt: str, max_tokens: int = 1024) -> str | None:
    """Call Gemini; returns None on any failure (caller must handle fallback)."""
    settings = get_settings()
    if not settings.gemini_api_key:
        return None
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{GEMINI_URL}?key={settings.gemini_api_key}",
                json={"contents": [{"parts": [{"text": prompt}]}],
                      "generationConfig": {"maxOutputTokens": max_tokens}},
            )
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        return None
async def get_query_variants(question: str) -> list[str]:
    """Expand a question into 3 variants for better retrieval recall."""
    rewritten = await gemini_generate(
        f"Rewrite this immigration question 2 different ways, same meaning, "
        f"one per line, no numbering:\n{question}"
    )
    variants = [question]
    if rewritten:
        variants += [line.strip() for line in rewritten.splitlines() if line.strip()][:2]
    return variants
