from app.core.prompts import SYSTEM_PROMPT


def test_prompt_has_placeholders():
    formatted = SYSTEM_PROMPT.format(context="CTX", chat_history="HIST")
    assert "CTX" in formatted and "HIST" in formatted


def test_prompt_has_guardrails():
    assert "ONLY" in SYSTEM_PROMPT
    assert "knowledge base" in SYSTEM_PROMPT
