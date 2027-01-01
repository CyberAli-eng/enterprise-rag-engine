"""Creating the Pinecone index. Only the network client is fake."""
import types

import pinecone
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import get_settings
from app.services import vector_store


class _FakePinecone:
    def __init__(self, existing=(), dimensions=None):
        self.existing = [{"name": name} for name in existing]
        self.dimensions = dict(dimensions or {})
        self.created = []
        self.described = []
        self.deleted = []

    def __call__(self, api_key):
        return self

    def list_indexes(self):
        return self.existing

    def create_index(self, **kwargs):
        self.created.append(kwargs)
        self.dimensions[kwargs["name"]] = kwargs["dimension"]

    def describe_index(self, name):
        self.described.append(name)
        return {"dimension": self.dimensions[name]}

    def delete_index(self, name):
        self.deleted.append(name)

    def Index(self, name, **kwargs):
        return name


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # ignore a developer's local .env
    monkeypatch.setenv("PINECONE_API_KEY", "test-key")
    monkeypatch.setenv("PINECONE_INDEX", "docs")
    get_settings.cache_clear()
    vector_store._get_pinecone_index.cache_clear()
    vector_store.get_vector_store.cache_clear()
    yield
    get_settings.cache_clear()
    vector_store._get_pinecone_index.cache_clear()
    vector_store.get_vector_store.cache_clear()


@pytest.mark.parametrize("provider", ["local", "openai"])
def test_new_index_gets_the_dimension_of_the_model(settings, monkeypatch, provider):
    client = _FakePinecone(existing=["other"])
    monkeypatch.setattr(pinecone, "Pinecone", client)
    monkeypatch.setenv("EMBEDDING_PROVIDER", provider)
    monkeypatch.setattr(vector_store, "get_embeddings", lambda: DeterministicFakeEmbedding(size=768))

    assert vector_store._get_pinecone_index() == "docs"
    assert [(index["name"], index["dimension"]) for index in client.created] == [("docs", 768)]


def test_existing_index_does_not_run_the_model(settings, monkeypatch):
    client = _FakePinecone(existing=["docs"])
    monkeypatch.setattr(pinecone, "Pinecone", client)
    monkeypatch.setattr(vector_store, "get_embeddings", lambda: pytest.fail("the model was loaded"))

    assert vector_store._get_pinecone_index() == "docs"
    assert client.created == []


def test_existing_index_with_matching_dimension_succeeds(settings, monkeypatch):
    client = _FakePinecone(existing=["docs"], dimensions={"docs": 768})
    monkeypatch.setattr(pinecone, "Pinecone", client)

    store = vector_store._get_pinecone_store(DeterministicFakeEmbedding(size=768))
    assert store._index == "docs"
    assert client.described == ["docs"]
    assert client.created == []
    assert client.deleted == []


def test_existing_index_with_attribute_describe_response_succeeds(settings, monkeypatch):
    client = _FakePinecone(existing=["docs"])
    monkeypatch.setattr(client, "describe_index", lambda name: types.SimpleNamespace(dimension=768))
    monkeypatch.setattr(pinecone, "Pinecone", client)

    store = vector_store._get_pinecone_store(DeterministicFakeEmbedding(size=768))
    assert store._index == "docs"


def test_existing_index_with_mismatched_dimension_raises_clear_error(settings, monkeypatch):
    client = _FakePinecone(existing=["docs"], dimensions={"docs": 384})
    monkeypatch.setattr(pinecone, "Pinecone", client)

    with pytest.raises(ValueError) as exc_info:
        vector_store._get_pinecone_store(DeterministicFakeEmbedding(size=768))

    message = str(exc_info.value)
    assert "docs" in message
    assert "384" in message
    assert "768" in message
    assert "matching embedding model" in message
    assert "new" in message and "ingest" in message
    assert client.created == []
    assert client.deleted == []
    assert client.existing == [{"name": "docs"}]


def test_get_vector_store_caches_dimension_check_on_match(settings, monkeypatch):
    client = _FakePinecone(existing=["docs"], dimensions={"docs": 768})
    monkeypatch.setattr(pinecone, "Pinecone", client)
    monkeypatch.setenv("VECTOR_STORE", "pinecone")
    get_settings.cache_clear()

    embed_calls = 0

    class _CountingEmbedding(DeterministicFakeEmbedding):
        def embed_query(self, text: str) -> list[float]:
            nonlocal embed_calls
            embed_calls += 1
            return super().embed_query(text)

    monkeypatch.setattr(vector_store, "get_embeddings", lambda: _CountingEmbedding(size=768))

    first = vector_store.get_vector_store()
    second = vector_store.get_vector_store()

    assert first is second
    assert client.described == ["docs"]
    assert embed_calls == 1


def test_get_vector_store_does_not_cache_dimension_mismatch(settings, monkeypatch):
    client = _FakePinecone(existing=["docs"], dimensions={"docs": 384})
    monkeypatch.setattr(pinecone, "Pinecone", client)
    monkeypatch.setenv("VECTOR_STORE", "pinecone")
    get_settings.cache_clear()

    monkeypatch.setattr(vector_store, "get_embeddings", lambda: DeterministicFakeEmbedding(size=768))
    with pytest.raises(ValueError):
        vector_store.get_vector_store()

    monkeypatch.setattr(vector_store, "get_embeddings", lambda: DeterministicFakeEmbedding(size=384))
    store = vector_store.get_vector_store()
    assert store._index == "docs"
    assert client.described == ["docs", "docs"]
