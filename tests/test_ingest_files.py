"""PDF and DOCX files through the HTTP API, down to the page cited in the answer."""
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel

from app.api import routes_ingest
from app.config import get_settings
from app.core import security
from app.main import app
from app.services import rag_pipeline
from app.services.vector_store import Stored
from tests.test_parsing import make_docx, make_pdf

HEADERS = {"X-API-Key": "key"}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # ignore a developer's local .env
    monkeypatch.setenv("API_KEYS", "key")
    monkeypatch.delenv("API_KEY_TENANTS", raising=False)
    monkeypatch.delenv("STRICT_TENANT_BINDING", raising=False)
    get_settings.cache_clear()
    security._request_log.clear()
    stored = []

    def fake_add(chunks, tenant_id, requested_after):
        stored.extend(chunks)
        return Stored(len(chunks), {chunk.metadata["source"]: f"id of {chunk.metadata['source']}" for chunk in chunks})

    monkeypatch.setattr(routes_ingest, "add_documents", fake_add)
    yield TestClient(app), stored
    get_settings.cache_clear()


def _upload(http, *files):
    return http.post("/ingest", files=[("files", f) for f in files], data={"tenant_id": "acme"}, headers=HEADERS)


def test_pdf_and_docx_are_ingested(client):
    http, stored = client
    resp = _upload(http, ("policy.pdf", make_pdf("Page one", "Page two")), ("policy.docx", make_docx()))
    assert resp.status_code == 200
    assert resp.json()["documents_ingested"] == 2  # files, not pages
    assert [(c.metadata["source"], c.metadata.get("page")) for c in stored] == [
        ("policy.pdf", 1), ("policy.pdf", 2), ("policy.docx", None)]


def test_upload_reports_its_ids_and_the_pages_without_text(client):
    http, _ = client
    resp = _upload(http, ("scan.pdf", make_pdf("Page one", "", "Page three", "")), ("notes.txt", b"hello"))
    assert resp.json()["files"] == [
        {"source": "scan.pdf", "upload_id": "id of scan.pdf", "pages_without_text": [2, 4]},
        {"source": "notes.txt", "upload_id": "id of notes.txt", "pages_without_text": []}]


def test_files_with_the_same_name_share_one_upload(client):
    http, _ = client
    resp = _upload(http, ("a.pdf", make_pdf("One", "")), ("a.pdf", make_pdf("", "Two")))
    assert resp.json()["documents_ingested"] == 2
    assert resp.json()["files"] == [{"source": "a.pdf", "upload_id": "id of a.pdf", "pages_without_text": [2]},
                                    {"source": "a.pdf", "upload_id": "id of a.pdf", "pages_without_text": [1]}]


def test_one_bad_file_stores_nothing(client):
    http, stored = client
    resp = _upload(http, ("good.txt", b"hello"), ("broken.pdf", b"not a pdf"))
    assert resp.status_code == 400
    assert "broken.pdf" in resp.json()["detail"]
    assert stored == []


def test_oversized_file_is_rejected(client):
    http, stored = client
    resp = _upload(http, ("big.txt", b"a" * (5 * 1024 * 1024 + 1)))
    assert resp.status_code == 400
    assert "5MB" in resp.json()["detail"]
    assert stored == []


def test_too_many_files_are_rejected(client):
    http, stored = client
    resp = _upload(http, *[(f"{i}.txt", b"x") for i in range(21)])
    assert resp.status_code == 400
    assert "at most 20" in resp.json()["detail"]
    assert stored == []


def test_slow_ingest_does_not_block_other_requests(client, monkeypatch):
    http, _ = client
    started, release = threading.Event(), threading.Event()

    def slow_add(chunks, tenant_id, requested_after):
        started.set()
        release.wait(timeout=10)
        return Stored(len(chunks), {"a.txt": "id"})

    monkeypatch.setattr(routes_ingest, "add_documents", slow_add)
    with http, ThreadPoolExecutor() as pool:  # `with http` keeps both requests on one event loop
        upload = pool.submit(_upload, http, ("a.txt", b"hello"))
        assert started.wait(timeout=5)
        health = pool.submit(http.get, "/health")
        try:
            assert health.result(timeout=3).status_code == 200
        finally:
            release.set()
        assert upload.result(timeout=5).status_code == 200


def test_answer_cites_the_pdf_page(client, monkeypatch):
    http, _ = client
    chunk = Document(page_content="24 days", metadata={"source": "policy.pdf", "page": 3, "tenant_id": "acme",
                                                          "upload_id": "1f"})
    monkeypatch.setattr(rag_pipeline, "similarity_search", lambda *a, **k: [chunk])
    monkeypatch.setattr(rag_pipeline, "get_llm", lambda: FakeListChatModel(responses=["24 days [1]"]))
    resp = http.post("/query", json={"question": "Leave?", "tenant_id": "acme"}, headers=HEADERS)
    assert resp.json() == {"answer": "24 days [1]",
                           "sources": [{"source": "policy.pdf", "snippet": "24 days", "page": 3, "upload_id": "1f"}]}
    assert "(source: policy.pdf, page 3)" in rag_pipeline._format_context([chunk])
