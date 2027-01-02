"""API keys bound to tenants via API_KEY_TENANTS may only use their own tenants."""
import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import routes_ingest, routes_query
from app.config import get_settings
from app.core import security
from app.core.security import authorize_tenant
from app.main import app
from app.models.schemas import QueryResponse
from app.services.vector_store import Stored

BINDINGS = {"acme-key": ["acme"], "multi-key": ["acme", "globex"], "admin-key": ["*"]}


@pytest.fixture(autouse=True)
def bound_keys(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # ignore a developer's local .env
    monkeypatch.setenv("API_KEYS", "acme-key,multi-key,admin-key,legacy-key")
    monkeypatch.setenv("API_KEY_TENANTS", json.dumps(BINDINGS))
    monkeypatch.delenv("STRICT_TENANT_BINDING", raising=False)
    get_settings.cache_clear()
    security._request_log.clear()
    yield
    get_settings.cache_clear()
    security._request_log.clear()


def _status(api_key, requested):
    with pytest.raises(HTTPException) as exc:
        authorize_tenant(api_key, requested)
    return exc.value.status_code


# --- authorize_tenant -------------------------------------------------------

def test_bound_key_may_use_its_own_tenant():
    assert authorize_tenant("acme-key", "acme") == "acme"


def test_bound_key_is_forbidden_from_other_tenants():
    assert _status("acme-key", "globex") == 403
    assert _status("acme-key", "default") == 403


def test_single_tenant_key_does_not_need_tenant_id():
    assert authorize_tenant("acme-key", None) == "acme"


def test_multi_tenant_key_must_choose_a_tenant():
    assert _status("multi-key", None) == 400
    assert authorize_tenant("multi-key", "globex") == "globex"
    assert _status("multi-key", "initech") == 403


def test_wildcard_key_may_use_any_tenant():
    assert authorize_tenant("admin-key", "initech") == "initech"


def test_wildcard_key_must_name_a_tenant():
    assert _status("admin-key", None) == 400


def test_unbound_key_may_use_any_tenant_but_must_name_it():
    assert authorize_tenant("legacy-key", "globex") == "globex"
    assert _status("legacy-key", None) == 400


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_tenant_counts_as_missing(blank):
    assert _status("legacy-key", blank) == 400
    assert authorize_tenant("acme-key", blank) == "acme"


def test_strict_mode_rejects_unbound_keys(monkeypatch):
    monkeypatch.setenv("STRICT_TENANT_BINDING", "true")
    get_settings.cache_clear()
    assert _status("legacy-key", "globex") == 403
    assert authorize_tenant("acme-key", None) == "acme"  # bound keys still work


def test_without_api_keys_local_dev_is_unrestricted(monkeypatch):
    monkeypatch.setenv("API_KEYS", "")
    get_settings.cache_clear()
    assert authorize_tenant("anonymous", "globex") == "globex"
    assert _status("anonymous", None) == 400  # still no silent fallback tenant


# --- through the HTTP routes --------------------------------------------------

@pytest.fixture
def client(monkeypatch):
    calls = {}

    def fake_answer(question, tenant_id=None):
        calls["query"] = tenant_id
        return QueryResponse(answer="ok", sources=[])

    def fake_add(chunks, tenant_id=None, requested_after=None):
        calls["ingest"] = tenant_id
        return Stored(len(chunks), {chunk.metadata["source"]: "id" for chunk in chunks})

    monkeypatch.setattr(routes_query, "answer_question", fake_answer)
    monkeypatch.setattr(routes_ingest, "add_documents", fake_add)
    return TestClient(app), calls


def test_query_for_another_tenant_is_forbidden_before_retrieval(client):
    http, calls = client
    resp = http.post("/query", json={"question": "Pricing?", "tenant_id": "globex"},
                     headers={"X-API-Key": "acme-key"})
    assert resp.status_code == 403
    assert "query" not in calls  # nothing was searched


def test_query_without_tenant_uses_the_keys_tenant(client):
    http, calls = client
    resp = http.post("/query", json={"question": "Leave days?"}, headers={"X-API-Key": "acme-key"})
    assert resp.status_code == 200
    assert calls["query"] == "acme"


def test_ingest_into_another_tenant_is_forbidden(client):
    http, calls = client
    resp = http.post("/ingest", files={"files": ("a.md", b"hello", "text/markdown")},
                     data={"tenant_id": "globex"}, headers={"X-API-Key": "acme-key"})
    assert resp.status_code == 403
    assert "ingest" not in calls


def test_ingest_without_tenant_uses_the_keys_tenant(client):
    http, calls = client
    resp = http.post("/ingest", files={"files": ("a.md", b"hello", "text/markdown")},
                     headers={"X-API-Key": "acme-key"})
    assert resp.status_code == 200
    assert calls["ingest"] == "acme"
    assert resp.json()["tenant_id"] == "acme"


def test_query_without_any_tenant_is_rejected_before_retrieval(client):
    http, calls = client
    resp = http.post("/query", json={"question": "Leave days?"}, headers={"X-API-Key": "legacy-key"})
    assert resp.status_code == 400
    assert "tenant_id" in resp.json()["detail"]
    assert "query" not in calls


def test_ingest_without_any_tenant_is_rejected(client):
    http, calls = client
    resp = http.post("/ingest", files={"files": ("a.md", b"hello", "text/markdown")},
                     headers={"X-API-Key": "legacy-key"})
    assert resp.status_code == 400
    assert "ingest" not in calls


def test_rate_limit_retry_after_uses_oldest_request(client, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")
    get_settings.cache_clear()
    now = 1000.0
    monkeypatch.setattr(security, "time", SimpleNamespace(time=lambda: now))
    http, _ = client

    def query():
        return http.post("/query", json={"question": "Leave days?"},
                         headers={"X-API-Key": "acme-key"})

    assert query().status_code == 200
    now = 1010.0
    assert query().status_code == 200

    # Fractional seconds must round up from the OLDEST accepted request;
    # rejected retries must not consume quota or restart the wait.
    for now, retry_after in [(1020.25, "40"), (1059.75, "1"), (1060.0, "1")]:
        resp = query()
        assert resp.status_code == 429
        assert resp.json()["detail"] == "Rate limit exceeded. Try again shortly."
        assert resp.headers.get("Retry-After") == retry_after

    now = 1060.125
    resp = query()
    assert resp.status_code == 200
    assert "Retry-After" not in resp.headers


def test_rate_limit_retry_after_when_limit_is_zero(client, monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")
    get_settings.cache_clear()
    http, _ = client
    # The existing zero limit denies all traffic, with no oldest request.
    # Keep that behaviour and provide the full window as a fallback hint.
    resp = http.post("/query", json={"question": "Leave days?"},
                     headers={"X-API-Key": "acme-key"})
    assert resp.status_code == 429
    assert resp.headers.get("Retry-After") == "60"


def test_refused_tenant_access_logs_warning_without_key(caplog):
    import hashlib
    import logging

    with caplog.at_level(logging.WARNING, logger="app.core.security"):
        assert authorize_tenant("acme-key", "acme") == "acme"
    assert caplog.records == []

    acme_hash = hashlib.sha256(b"acme-key").hexdigest()[:8]
    with caplog.at_level(logging.WARNING, logger="app.core.security"):
        assert _status("acme-key", "globex\nfake") == 403
    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert acme_hash in msg
    assert "'globex\\nfake'" in msg
    assert "acme-key" not in msg


def test_strict_unbound_key_logs_warning_without_key(monkeypatch, caplog):
    import hashlib
    import logging

    monkeypatch.setenv("STRICT_TENANT_BINDING", "true")
    get_settings.cache_clear()
    legacy_hash = hashlib.sha256(b"legacy-key").hexdigest()[:8]
    with caplog.at_level(logging.WARNING, logger="app.core.security"):
        assert _status("legacy-key", "globex") == 403
    assert len(caplog.records) == 1
    msg = caplog.records[0].getMessage()
    assert legacy_hash in msg
    assert "'globex'" in msg
    assert "legacy-key" not in msg
