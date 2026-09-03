import httpx
import pytest


def test_health(client):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in ("ok", "degraded")


def test_chat_requires_auth(client):
    resp = client.post("/api/v1/chat", json={"message": "hi"})
    assert resp.status_code in (401, 422)


@pytest.mark.asyncio
async def test_chat_mocked_llm(client, auth_headers, monkeypatch):
    from app.services.rag_chain import RAGChain

    async def fake_call(self, prompt):
        return "Mocked answer about our travel packages."

    async def fake_retrieve(self, query):
        return "CTX: Bali package $999", [
            {"text": "Bali package $999", "source": "test.pdf",
             "page": 1, "distance": 0.3}
        ]

    monkeypatch.setattr(RAGChain, "_call_ollama", fake_call)
    monkeypatch.setattr(RAGChain, "retrieve", fake_retrieve)

    resp = client.post(
        "/api/v1/chat",
        json={"message": "Bali packages?"},
        headers=auth_headers,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Mocked answer about our travel packages."
    assert body["sources"][0]["source"] == "test.pdf"
