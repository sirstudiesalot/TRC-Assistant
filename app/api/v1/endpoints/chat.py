from fastapi import APIRouter, Depends, Request

from app.api.v1.schemas.chat import ChatRequest, ChatResponse
from app.core.security import require_api_key
from app.services.rag_chain import RAGChain

router = APIRouter(tags=["chat"])
rag_chain = RAGChain()


@router.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_api_key)])
async def chat(request: Request, payload: ChatRequest):
    result = await rag_chain.generate(
        query=payload.message,
        chat_history=[h.model_dump() for h in payload.history] if payload.history else [],
    )
    return ChatResponse(**result)
