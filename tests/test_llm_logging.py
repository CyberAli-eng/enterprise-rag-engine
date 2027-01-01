"""Failures of the LLM call are logged as metadata only, never provider text."""
import logging
import os
import traceback

import pytest

os.environ.setdefault("API_KEYS", "test-key-123")
os.environ.setdefault("VECTOR_STORE", "chroma")
os.environ.setdefault("CHROMA_PERSIST_DIR", "./test_chroma_db")

from langchain_core.documents import Document  # noqa: E402

from app.services import rag_pipeline  # noqa: E402

MARKER = "SECRET-MARKER-tenant-document-text"


class _FakeChain:
    def __init__(self, exc):
        self._exc = exc

    def invoke(self, _payload):
        raise self._exc


class _FakePrompt:
    def __init__(self, exc):
        self._exc = exc

    def __or__(self, _other):
        return _FakeChain(self._exc)


def _wire_failing_llm(monkeypatch, exc):
    doc = Document(page_content="hello", metadata={"source": "policy.txt"})
    monkeypatch.setattr(rag_pipeline, "similarity_search", lambda q, k, tenant_id: [doc])
    monkeypatch.setattr(rag_pipeline, "_PROMPT", _FakePrompt(exc))
    monkeypatch.setattr(rag_pipeline, "get_llm", lambda: object())


class _ApiStatusError(Exception):
    status_code = 429
    request_id = "req_abc123"


def test_failed_llm_call_logs_metadata_not_provider_text(monkeypatch, caplog):
    exc = _ApiStatusError(f"provider response: {MARKER}")
    _wire_failing_llm(monkeypatch, exc)

    with caplog.at_level(logging.DEBUG, logger="app.services.rag_pipeline"):
        with pytest.raises(rag_pipeline.LLMProviderError) as raised:
            rag_pipeline.answer_question("What is the policy?", "acme")

    # The marker must not appear in the logs or in the raised error and its traceback.
    tb = "".join(traceback.format_exception(raised.value))
    assert MARKER not in caplog.text
    assert MARKER not in str(raised.value)
    assert MARKER not in tb
    assert "provider=openai" in caplog.text or "provider=" in caplog.text
    assert "error_type=_ApiStatusError" in caplog.text
    assert "status_code=429" in caplog.text
    assert "request_id=req_abc123" in caplog.text


def test_failed_llm_call_without_status_logs_error_type(monkeypatch, caplog):
    exc = ConnectionError(f"connection reset: {MARKER}")
    _wire_failing_llm(monkeypatch, exc)

    with caplog.at_level(logging.DEBUG, logger="app.services.rag_pipeline"):
        with pytest.raises(rag_pipeline.LLMProviderError):
            rag_pipeline.answer_question("What is the policy?", "acme")

    assert MARKER not in caplog.text
    assert "error_type=ConnectionError" in caplog.text
    assert "status_code=None" in caplog.text


def test_query_route_returns_502_without_logging_provider_text(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app

    exc = _ApiStatusError(f"provider response: {MARKER}")
    _wire_failing_llm(monkeypatch, exc)

    captured = []
    formatter = logging.Formatter()

    class _Capture(logging.Handler):
        def emit(self, record):
            entry = record.getMessage()
            if record.exc_info:
                entry += "\n" + formatter.formatException(record.exc_info)
            captured.append(entry)

    handler = _Capture()
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        client = TestClient(app)
        resp = client.post(
            "/query",
            json={"question": "What is our refund policy?", "tenant_id": "acme"},
            headers={"X-API-Key": "test-key-123"},
        )
    finally:
        root.removeHandler(handler)
    logged = "\n".join(captured)

    assert resp.status_code == 502
    assert resp.json() == {"detail": "Upstream LLM/vector store request failed"}
    assert MARKER not in resp.text
    assert MARKER not in logged
    assert "LLM call failed provider=" in logged
    assert "Failed to answer question" in logged
