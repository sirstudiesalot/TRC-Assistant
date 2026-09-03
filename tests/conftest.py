import os
import sys
from pathlib import Path

# Allow imports when running pytest from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Use temp dirs & dummy key for all tests
os.environ.setdefault("API_KEY", "test-key")
os.environ.setdefault("CHROMA_PERSIST_DIR", "/tmp/chroma_test")
os.environ.setdefault("RAW_PDF_DIR", "/tmp/raw_pdfs_test")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


@pytest.fixture
def auth_headers():
    return {"X-API-Key": "test-key"}
