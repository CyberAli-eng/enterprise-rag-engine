import os

os.environ.setdefault("API_KEYS", "test-key-123")
os.environ.setdefault("VECTOR_STORE", "chroma")
os.environ.setdefault("CHROMA_PERSIST_DIR", "./test_chroma_db")

from fastapi.testclient import TestClient  # noqa: E402

from app.api import routes_ingest, routes_query  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)


def test_health_is_public():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"


def test_root():
    resp = client.get("/")
    assert resp.status_code == 200


def test_query_requires_api_key():
    resp = client.post("/query", json={"question": "What is our refund policy?"})
    assert resp.status_code == 401


def test_query_rejects_bad_api_key():
    resp = client.post(
        "/query",
        json={"question": "What is our refund policy?"},
        headers={"X-API-Key": "wrong-key"},
    )
    assert resp.status_code == 401


def test_ingest_returns_json_502_when_upstream_fails(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom secret")

    monkeypatch.setattr(routes_ingest, "_parse_and_store", boom)
    resp = client.post(
        "/ingest",
        files={"files": ("policy.txt", b"policy", "text/plain")}, data={"tenant_id": "acme"},
        headers={"X-API-Key": "test-key-123"},
    )
    assert resp.status_code == 502
    assert resp.json() == {"detail": "Upstream embedding/vector store request failed"}
    assert "secret" not in resp.text


def test_query_returns_json_502_when_upstream_fails(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom secret")

    monkeypatch.setattr(routes_query, "answer_question", boom)
    resp = client.post(
        "/query",
        json={"question": "What is our refund policy?", "tenant_id": "acme"},
        headers={"X-API-Key": "test-key-123"},
    )
    assert resp.status_code == 502
    assert resp.json() == {"detail": "Upstream LLM/vector store request failed"}
    assert "secret" not in resp.text


def test_browser_apps_can_read_retry_after():
    resp = client.get("/health", headers={"Origin": "https://app.example"})
    assert resp.headers["Access-Control-Expose-Headers"] == "Retry-After"
