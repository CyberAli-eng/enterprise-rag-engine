"""Searches on Chroma stay correct while something else is being stored."""
import threading

import pytest
from chromadb.segment.impl.vector import local_persistent_hnsw
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.services import vector_store
from app.services.chroma_client import _Turns
from tests.test_reupload import _docs, _texts, store  # noqa: F401


@pytest.mark.parametrize("clients", ["one client", "two clients"])  # two first requests at once each create one
def test_search_is_complete_while_chroma_moves_chunks_into_its_index(store, monkeypatch, clients):  # noqa: F811
    # Chroma decides how many chunks to read from its index before it locks the index. After about
    # 100 changes it moves chunks there. If that happens in between, the search misses them.
    store.add_documents(_docs("leave.md", "globex 1", "globex 2"), tenant_id="globex")
    upload = threading.Thread(
        target=store.add_documents, args=(_docs("big.md", *(f"acme {i}" for i in range(150))), "acme"))
    real_lock = local_persistent_hnsw.ReadRWLock

    def upload_before_locking(lock):
        if threading.current_thread() is not upload and upload.ident is None:
            if clients == "two clients":
                vector_store.get_vector_store.cache_clear()
            upload.start()
            upload.join(timeout=2)  # it can only finish now if the search doesn't keep it waiting
        return real_lock(lock)

    monkeypatch.setattr(local_persistent_hnsw, "ReadRWLock", upload_before_locking)
    assert _texts(store, "globex") == {"globex 1", "globex 2"}
    upload.join(timeout=30)
    assert not upload.is_alive()
    assert len(store.similarity_search("leave", k=200, tenant_id="acme")) == 150


def test_interrupted_search_does_not_block_later_writes(monkeypatch):
    turns = _Turns()

    def interrupt(condition):
        raise KeyboardInterrupt

    with turns.write():
        with monkeypatch.context() as m:
            m.setattr(turns._changed, "wait_for", interrupt)
            with pytest.raises(KeyboardInterrupt), turns.search():
                pass
    wrote = threading.Event()

    def write():
        with turns.write():
            wrote.set()

    threading.Thread(target=write, daemon=True).start()
    assert wrote.wait(timeout=5)


def test_computing_embeddings_does_not_hold_up_searches(store, monkeypatch):  # noqa: F811
    embedding, searched = threading.Event(), threading.Event()

    class SlowEmbedding(DeterministicFakeEmbedding):
        def embed_documents(self, texts):
            if texts == ["slow"]:
                embedding.set()
                assert searched.wait(timeout=10)
            return super().embed_documents(texts)

    monkeypatch.setattr(vector_store, "get_embeddings", lambda: SlowEmbedding(size=64))
    store.add_documents(_docs("leave.md", "24 days"), tenant_id="acme")
    upload = threading.Thread(target=store.add_documents, args=(_docs("other.md", "slow"), "acme"))
    upload.start()
    assert embedding.wait(timeout=10)
    assert _texts(store, "acme") == {"24 days"}
    searched.set()
    upload.join(timeout=10)
    assert _texts(store, "acme") == {"24 days", "slow"}
