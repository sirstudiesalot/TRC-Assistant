from fastapi import HTTPException
import pytest

from app.core.security import require_api_key


@pytest.mark.asyncio
async def test_valid_key():
    assert await require_api_key("test-key") == "test-key"


@pytest.mark.asyncio
async def test_invalid_key():
    with pytest.raises(HTTPException) as exc:
        await require_api_key("wrong")
    assert exc.value.status_code == 401
