"""Uploading a new version of a document replaces the old one, inside one tenant only."""
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import get_settings
from app.services import vector_store


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # ignore a developer's local .env
    monkeypatch.setenv("VECTOR_STORE", "chroma")
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("CHROMA_COLLECTION", "reupload_test")
    get_settings.cache_clear()
    vector_store.get_vector_store.cache_clear()
    monkeypatch.setattr(vector_store, "get_embeddings", lambda: DeterministicFakeEmbedding(size=64))
    yield vector_store
    get_settings.cache_clear()
    vector_store.get_vector_store.cache_clear()


def _docs(source, *texts):
    return [Document(page_content=t, metadata={"source": source}) for t in texts]


def _texts(store, tenant):
    return {d.page_content for d in store.similarity_search("leave", k=20, tenant_id=tenant)}


def test_reupload_replaces_the_old_version(store):
    store.add_documents(_docs("leave.md", "24 days"), tenant_id="acme")
    store.add_documents(_docs("leave.md", "26 days"), tenant_id="acme")
    assert _texts(store, "acme") == {"26 days"}


def test_shorter_new_version_leaves_no_old_chunks_behind(store):
    store.add_documents(_docs("leave.md", "old 1", "old 2", "old 3"), tenant_id="acme")
    store.add_documents(_docs("leave.md", "new 1"), tenant_id="acme")
    assert _texts(store, "acme") == {"new 1"}


def test_reupload_does_not_touch_other_tenants_or_other_documents(store):
    store.add_documents(_docs("leave.md", "globex leave"), tenant_id="globex")
    store.add_documents(_docs("pricing.md", "acme pricing"), tenant_id="acme")
    store.add_documents(_docs("leave.md", "acme leave v1"), tenant_id="acme")
    store.add_documents(_docs("leave.md", "acme leave v2"), tenant_id="acme")
    assert _texts(store, "globex") == {"globex leave"}
    assert _texts(store, "acme") == {"acme pricing", "acme leave v2"}


def test_chunks_stored_before_stable_ids_are_replaced_too(store):
    # Older versions of the engine stored chunks under random ids.
    legacy = Document(page_content="24 days", metadata={"source": "leave.md", "tenant_id": "acme"})
    store.get_vector_store().add_documents([legacy])
    store.add_documents(_docs("leave.md", "26 days"), tenant_id="acme")
    assert _texts(store, "acme") == {"26 days"}


def test_failed_upload_keeps_the_old_version(store, monkeypatch):
    store.add_documents(_docs("leave.md", "24 days"), tenant_id="acme")

    def broken(*args, **kwargs):
        raise RuntimeError("embedding service down")

    with monkeypatch.context() as m:
        m.setattr(store.get_vector_store(), "add_documents", broken)
        with pytest.raises(RuntimeError):
            store.add_documents(_docs("leave.md", "26 days"), tenant_id="acme")
    assert _texts(store, "acme") == {"24 days"}


def test_two_files_with_the_same_name_in_one_upload_are_both_kept(store):
    store.add_documents(_docs("notes.md", "first", "second"), tenant_id="acme")
    assert _texts(store, "acme") == {"first", "second"}


class _FakePineconeIndex:
    """The parts of a Pinecone index the engine uses, including paged id listing."""

    def __init__(self):
        self.vectors = {}

    def upsert(self, vectors, **kwargs):
        for v in vectors:
            chunk_id, _, metadata = v if isinstance(v, tuple) else (v["id"], v["values"], v["metadata"])
            self.vectors[chunk_id] = metadata

        class Result:
            upserted_count = len(vectors)

            def get(self):
                return self

        return Result()

    def list(self, prefix, **kwargs):
        matching = [i for i in self.vectors if i.startswith(prefix)]
        for start in range(0, len(matching), 2):
            yield matching[start:start + 2]

    def delete(self, ids, **kwargs):
        for chunk_id in ids:
            del self.vectors[chunk_id]


def test_reupload_replaces_the_old_version_on_pinecone(store, monkeypatch):
    # Goes through the real LangChain PineconeVectorStore; only the network client is fake.
    index = _FakePineconeIndex()
    monkeypatch.setenv("VECTOR_STORE", "pinecone")
    get_settings.cache_clear()
    monkeypatch.setattr(store, "_get_pinecone_index", lambda: index)

    store.add_documents(_docs("leave.md", "globex leave"), tenant_id="globex")
    store.add_documents(_docs("pricing.md", "acme pricing"), tenant_id="acme")
    store.add_documents(_docs("leave.md", "old 1", "old 2", "old 3", "old 4"), tenant_id="acme")
    store.add_documents(_docs("leave.md", "new 1"), tenant_id="acme")

    assert sorted((m["tenant_id"], m["text"]) for m in index.vectors.values()) == [
        ("acme", "acme pricing"), ("acme", "new 1"), ("globex", "globex leave")]
