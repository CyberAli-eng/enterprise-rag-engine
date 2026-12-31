"""Nothing from one tenant may reach the model, or the answer, when another tenant asks.

The retrieval tests check what the search returns. These check everything the model is sent, so
they also catch text that never went through the search: an example answer pasted into the
system prompt, chat history, or a cache that forgets the tenant.
"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.config import get_settings
from app.core import security
from app.main import app
from app.services import rag_pipeline, vector_store

SAMPLES = Path(__file__).resolve().parents[1] / "sample_docs"
DOCUMENTS = {"acme": SAMPLES / "acme" / "employee-handbook.md", "globex": SAMPLES / "globex" / "pricing.md"}
HEADERS = {"X-API-Key": "key"}
QUESTION = "What should I know?"  # names no tenant, so any name in the prompt was put there by the app


def _traces(tenant):
    """Text that gives a tenant away: its name, its file name and every line of its document."""
    document = DOCUMENTS[tenant]
    lines = (line.strip("#- ") for line in document.read_text(encoding="utf-8").splitlines())
    return [tenant, document.name, *(line for line in lines if line)]


def _found(tenant, text):
    return [trace for trace in _traces(tenant) if trace.lower() in text.lower()]


@pytest.fixture
def prompts(monkeypatch, tmp_path):
    """Both tenants' sample documents in a real Chroma store. Yields every prompt the model gets."""
    monkeypatch.chdir(tmp_path)  # ignore a developer's local .env
    monkeypatch.setenv("API_KEYS", "key")
    monkeypatch.delenv("API_KEY_TENANTS", raising=False)
    monkeypatch.delenv("STRICT_TENANT_BINDING", raising=False)
    monkeypatch.setenv("VECTOR_STORE", "chroma")
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("CHROMA_COLLECTION", "prompt_isolation_test")
    monkeypatch.setenv("RETRIEVAL_K", "50")  # more than everything stored, so only the filter keeps text out
    get_settings.cache_clear()
    vector_store.get_vector_store.cache_clear()
    security._request_log.clear()
    monkeypatch.setattr(vector_store, "get_embeddings", lambda: DeterministicFakeEmbedding(size=64))

    sent = []

    def fake_model(prompt):
        sent.append(prompt.to_string())
        return AIMessage(content=sent[-1])  # repeats all it was told, so a leak also shows in the answer

    monkeypatch.setattr(rag_pipeline, "get_llm", lambda: RunnableLambda(fake_model))

    for tenant, document in DOCUMENTS.items():
        response = TestClient(app).post("/ingest", headers=HEADERS, data={"tenant_id": tenant},
                                        files={"files": (document.name, document.read_bytes())})
        assert response.status_code == 200
    yield sent
    get_settings.cache_clear()
    vector_store.get_vector_store.cache_clear()
    security._request_log.clear()


@pytest.mark.parametrize("first, second", [("acme", "globex"), ("globex", "acme")])
def test_prompt_and_answer_contain_nothing_from_the_other_tenant(prompts, first, second):
    # The same question from both, one after the other: that is how a shared cache or history leaks.
    for tenant, other in [(first, second), (second, first)]:
        already_sent = len(prompts)
        response = TestClient(app).post("/query", headers=HEADERS,
                                        json={"question": QUESTION, "tenant_id": tenant})
        assert response.status_code == 200

        assert _found(other, response.text) == []
        for prompt in prompts[already_sent:]:
            assert _found(other, prompt) == []
        # The answer repeats the prompt, so this proves the tenant's own document was in it.
        assert _found(tenant, response.json()["answer"]) == _traces(tenant)
