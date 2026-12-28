"""Creating the Pinecone index. Only the network client is fake."""
import pinecone
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import get_settings
from app.services import vector_store


class _FakePinecone:
    def __init__(self, existing=()):
        self.existing = [{"name": name} for name in existing]
        self.created = []

    def __call__(self, api_key):
        return self

    def list_indexes(self):
        return self.existing

    def create_index(self, **kwargs):
        self.created.append(kwargs)

    def Index(self, name):
        return name


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # ignore a developer's local .env
    monkeypatch.setenv("PINECONE_API_KEY", "test-key")
    monkeypatch.setenv("PINECONE_INDEX", "docs")
    get_settings.cache_clear()
    vector_store._get_pinecone_index.cache_clear()
    yield
    get_settings.cache_clear()
    vector_store._get_pinecone_index.cache_clear()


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
