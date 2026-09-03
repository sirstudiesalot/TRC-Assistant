import httpx
from fastapi import APIRouter
from pydantic import BaseModel

from app.config import get_settings

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str
    llm_available: bool
    version: str


@router.get("/health", response_model=HealthResponse)
async def health_check():
    settings = get_settings()
    llm_ok = False
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            resp = await client.get(f"{settings.ollama_base_url}/api/tags")
            llm_ok = resp.status_code == 200
    except httpx.HTTPError:
        pass
    return HealthResponse(
        status="ok" if llm_ok else "degraded",
        llm_available=llm_ok,
        version="1.0.0",
    )
