# ruff: noqa: F811
"""Deleting a document hides it at once, removes its text soon after, and stays inside one tenant."""
import threading

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.api import routes_documents, routes_ingest
from app.config import get_settings
from app.core import security
from app.main import app
from app.services import uploads, vector_store
from tests.test_pinecone import pinecone  # noqa: F401
from tests.test_reupload import _docs, _texts, store  # noqa: F401


def _clean_up_later(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(uploads, "GRACE_SECONDS", -1.0)
        vector_store.clean_up()


def _stored(store):
    return set(store.get_vector_store().get()["documents"])


def test_deleted_document_is_gone_from_searches_at_once(store):
    store.add_documents(_docs("leave.md", "24 days", "ask HR"), tenant_id="acme")
    store.add_documents(_docs("pricing.md", "acme pricing"), tenant_id="acme")
    store.add_documents(_docs("leave.md", "globex leave"), tenant_id="globex")
    assert store.delete_document("leave.md", tenant_id="acme")
    assert _texts(store, "acme") == {"acme pricing"}
    assert _texts(store, "globex") == {"globex leave"}


def test_deleted_text_is_removed_from_the_store(store, monkeypatch):
    store.add_documents(_docs("leave.md", "old"), tenant_id="acme")
    store.add_documents(_docs("leave.md", "24 days", "ask HR"), tenant_id="acme")
    store.add_documents(_docs("pricing.md", "pricing"), tenant_id="acme")
    store.delete_document("leave.md", tenant_id="acme")
    assert "24 days" in _stored(store)  # searches that already started may still need it
    _clean_up_later(monkeypatch)
    assert _stored(store) == {"pricing"}


def test_deleting_what_is_not_there_says_so(store):
    store.add_documents(_docs("leave.md", "globex leave"), tenant_id="globex")
    assert not store.delete_document("leave.md", tenant_id="acme")
    assert store.delete_document("leave.md", tenant_id="globex")
    assert not store.delete_document("leave.md", tenant_id="globex")  # its chunks are still stored


def test_deleted_document_can_be_uploaded_again(store, monkeypatch):
    store.add_documents(_docs("leave.md", "24 days"), tenant_id="acme")
    store.delete_document("leave.md", tenant_id="acme")
    store.add_documents(_docs("leave.md", "26 days"), tenant_id="acme")
    assert _texts(store, "acme") == {"26 days"}
    _clean_up_later(monkeypatch)
    assert _stored(store) == {"26 days"}
    assert store.delete_document("leave.md", tenant_id="acme")
    assert _texts(store, "acme") == set()


@pytest.mark.parametrize("replaces", [True, False])
def test_upload_that_started_before_the_delete_does_not_bring_it_back(store, monkeypatch, replaces):
    if replaces:
        store.add_documents(_docs("leave.md", "24 days"), tenant_id="acme")
    chroma = store.get_vector_store()
    real_add, storing, deleted = chroma.add_documents, threading.Event(), threading.Event()

    def slow_add(*args, **kwargs):
        storing.set()
        assert deleted.wait(timeout=10)
        return real_add(*args, **kwargs)

    monkeypatch.setattr(chroma, "add_documents", slow_add)
    upload = threading.Thread(target=store.add_documents, args=(_docs("leave.md", "26 days"), "acme"))
    upload.start()
    assert storing.wait(timeout=10)
    assert store.delete_document("leave.md", tenant_id="acme")
    deleted.set()
    upload.join()
    assert _texts(store, "acme") == set()
    _clean_up_later(monkeypatch)
    assert _stored(store) == set()


def test_documents_the_upload_table_does_not_know_can_be_deleted(store, monkeypatch):
    store.add_documents(_docs("leave.md", "24 days"), tenant_id="acme")
    monkeypatch.setenv("UPLOAD_TABLE_PATH", "new/uploads.db")  # as if the old file was lost
    get_settings.cache_clear()
    assert store.delete_document("leave.md", tenant_id="acme")
    assert _texts(store, "acme") == set()
    _clean_up_later(monkeypatch)
    assert _stored(store) == set()


def test_failing_to_remove_old_chunks_is_reported_and_can_be_retried(store, monkeypatch):
    # Chunks from before v1.1 aren't in the table, so nothing else would remove them later.
    legacy = Document(page_content="24 days", metadata={"source": "leave.md", "tenant_id": "acme"})
    store.get_vector_store().add_documents([legacy])

    def broken(*args, **kwargs):
        raise RuntimeError("vector store down")

    with monkeypatch.context() as m:
        m.setattr(store.get_vector_store(), "delete", broken)
        with pytest.raises(RuntimeError, match="vector store down"):
            store.delete_document("leave.md", tenant_id="acme")
    assert _texts(store, "acme") == set()
    assert store.delete_document("leave.md", tenant_id="acme")
    assert _stored(store) == set()


@pytest.mark.parametrize("tenant", ["", "  ", None])
def test_delete_without_a_tenant_is_refused(store, tenant):
    with pytest.raises(vector_store.MissingTenantError):
        store.delete_document("leave.md", tenant_id=tenant)


def test_delete_on_pinecone(pinecone, monkeypatch):
    vector_store.add_documents(_docs("leave.md", *(f"old {i}" for i in range(70))), tenant_id="acme")
    vector_store.add_documents(_docs("leave.md", "globex leave"), tenant_id="globex")
    assert vector_store.delete_document("leave.md", tenant_id="acme")
    assert _texts(vector_store, "acme") == set()
    _clean_up_later(monkeypatch)
    assert pinecone.stored() == ["globex leave"]
    assert _texts(vector_store, "globex") == {"globex leave"}


# --- through the HTTP API ---

@pytest.fixture
def http(store, monkeypatch):
    monkeypatch.setenv("API_KEYS", "acme-key,admin-key")
    monkeypatch.setenv("API_KEY_TENANTS", '{"acme-key": ["acme"], "admin-key": ["*"]}')
    get_settings.cache_clear()
    security._request_log.clear()
    store.add_documents(_docs("leave.md", "acme leave"), tenant_id="acme")
    store.add_documents(_docs("leave.md", "globex leave"), tenant_id="globex")
    return TestClient(app)


def _delete(http, key="acme-key", **body):
    return http.post("/documents/delete", json=body, headers={"X-API-Key": key})


def test_delete_endpoint(http, store):
    resp = _delete(http, source="leave.md")  # a key bound to one tenant doesn't need to name it
    assert (resp.status_code, resp.json()) == (200, {"source": "leave.md", "tenant_id": "acme"})
    assert _texts(store, "acme") == set()
    assert _delete(http, source="leave.md").status_code == 404


def test_delete_endpoint_keeps_tenants_apart(http, store):
    assert _delete(http, source="leave.md", tenant_id="globex").status_code == 403
    assert _delete(http, key="admin-key", source="leave.md").status_code == 400
    assert _delete(http, key="wrong", source="leave.md", tenant_id="globex").status_code == 401
    assert _delete(http, source="").status_code == 422
    assert _texts(store, "globex") == {"globex leave"}


@pytest.mark.parametrize("uploaded_after_the_delete", [None, "new leave"])
def test_upload_that_was_still_being_read_does_not_bring_a_deleted_document_back(
        http, store, monkeypatch, uploaded_after_the_delete):
    real_parse, reading, deleted = routes_ingest.parse_file, threading.Event(), threading.Event()

    def slow_parse(name, raw):
        if raw == b"slow leave":
            reading.set()
            assert deleted.wait(timeout=10)
        return real_parse(name, raw)

    def upload(raw):
        resp = http.post("/ingest", files=[("files", ("leave.md", raw))], headers={"X-API-Key": "acme-key"})
        assert resp.status_code == 200

    monkeypatch.setattr(routes_ingest, "parse_file", slow_parse)
    slow = threading.Thread(target=upload, args=(b"slow leave",))
    slow.start()
    assert reading.wait(timeout=10)
    assert _delete(http, source="leave.md").status_code == 200
    if uploaded_after_the_delete:
        upload(uploaded_after_the_delete.encode())
    deleted.set()
    slow.join()
    assert _texts(store, "acme") == ({uploaded_after_the_delete} if uploaded_after_the_delete else set())


def test_failed_delete_is_an_error_without_details(http, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("secret connection string")

    monkeypatch.setattr(routes_documents, "delete_document", broken)
    resp = _delete(http, source="leave.md")
    assert resp.status_code == 502
    assert "secret" not in resp.text
