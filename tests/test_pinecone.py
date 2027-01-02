"""Uploading and searching on Pinecone, where new chunks can be searched only after a delay."""
import logging
import threading
import time

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import get_settings
from app.services import uploads, vector_store
from tests.pinecone_stand_in import pinecone_stand_in


class _PlainFloats(DeterministicFakeEmbedding):
    """The Pinecone SDK rejects the NumPy floats of the original."""

    def embed_query(self, text):
        return [float(x) for x in super().embed_query(text)]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


@pytest.fixture
def pinecone(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # ignore a developer's local .env
    monkeypatch.setenv("VECTOR_STORE", "pinecone")
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    monkeypatch.setenv("UPLOAD_TABLE_PATH", str(tmp_path / "uploads.db"))
    get_settings.cache_clear()
    vector_store.get_vector_store.cache_clear()
    monkeypatch.setattr(vector_store, "get_embeddings", lambda: _PlainFloats(size=8))
    with pinecone_stand_in() as (stand_in, index):
        monkeypatch.setattr(vector_store, "_get_pinecone_index", lambda: index)
        yield stand_in
    get_settings.cache_clear()
    vector_store.get_vector_store.cache_clear()


def _upload(*texts, source="leave.md", tenant="acme"):
    return vector_store.add_documents(
        [Document(page_content=text, metadata={"source": source}) for text in texts], tenant_id=tenant).chunks


def _texts(tenant="acme"):
    return {d.page_content for d in vector_store.similarity_search("leave", k=20, tenant_id=tenant)}


def test_uploads_replace_and_stay_inside_their_tenant(pinecone, monkeypatch):
    _upload("globex leave", tenant="globex")
    _upload("pricing", source="pricing.md")
    _upload(*(f"old {i}" for i in range(70)))
    _upload("new 1", "new 2")
    assert _texts() == {"new 1", "new 2", "pricing"}
    assert _texts("globex") == {"globex leave"}
    monkeypatch.setattr(uploads, "GRACE_SECONDS", -1)
    vector_store.clean_up()
    assert pinecone.stored() == ["globex leave", "new 1", "new 2", "pricing"]


def test_an_uploaded_document_can_be_searched_right_away(pinecone):
    pinecone.delay = 0.5
    _upload(*(f"part {i}" for i in range(12)))
    assert _texts() == {f"part {i}" for i in range(12)}


def test_a_replaced_document_is_never_missing_or_mixed(pinecone):
    pinecone.delay = 0.4
    _upload("v0 a", "v0 b", "v0 c")
    seen, done = [], threading.Event()

    def search():
        while not done.is_set():
            seen.append(frozenset(_texts()))

    searcher = threading.Thread(target=search)
    searcher.start()
    for version in (1, 2):
        _upload(*(f"v{version} {part}" for part in "abc"))
    time.sleep(0.2)
    done.set()
    searcher.join()
    versions = [frozenset(f"v{version} {part}" for part in "abc") for version in range(3)]
    assert set(seen) == set(versions)
    assert seen == sorted(seen, key=versions.index)  # and never goes back to an older one


def test_deleted_chunks_that_are_still_visible_stay_hidden(pinecone, monkeypatch):
    _upload("old")
    _upload("new")
    before_the_delete = pinecone._visible()
    monkeypatch.setattr(pinecone, "_visible", lambda: before_the_delete)
    monkeypatch.setattr(uploads, "GRACE_SECONDS", -1)
    vector_store.clean_up()
    assert pinecone.stored() == ["new"]
    assert _texts() == {"new"}


def test_chunks_from_v1_1_stay_searchable(pinecone):
    document = vector_store._document_id("acme", "leave.md")
    old = Document(page_content="v1.1", metadata={"source": "leave.md", "tenant_id": "acme"})
    vector_store.get_vector_store().add_documents([old], ids=[f"{document}#{'0' * 32}-0"])
    _upload("other", source="other.md")
    _upload("other, newer", source="other.md")
    assert _texts() == {"v1.1", "other, newer"}
    _upload("v1.2")
    assert _texts() == {"v1.2", "other, newer"}


def test_upload_succeeds_when_pinecone_does_not_catch_up_in_time(pinecone, monkeypatch, caplog):
    monkeypatch.setattr(vector_store.pinecone_writes, "MAX_WAIT_SECONDS", 0.3)
    pinecone.delay = 60
    with caplog.at_level(logging.WARNING):
        assert _upload("new") == 1
    assert "may not be searchable yet" in caplog.text
    pinecone.catch_up()
    assert _texts() == {"new"}


def test_upload_works_without_sequence_numbers(pinecone):
    # Only serverless indexes send them.
    pinecone.send_lsn = False
    assert _upload("old") == 1
    assert _upload("new") == 1
    assert pinecone.queries == 0
    assert _texts() == {"new"}


def test_a_passing_error_while_waiting_does_not_end_the_wait(pinecone, caplog):
    pinecone.delay = 4
    pinecone.failing_queries = 3  # the SDK itself tries three times
    with caplog.at_level(logging.WARNING):
        assert _upload("new") == 1
    assert "status 500" in caplog.text
    assert _texts() == {"new"}


@pytest.mark.parametrize("problem", ["refused", "no number"])
def test_the_wait_ends_early_when_it_cannot_succeed(pinecone, monkeypatch, problem):
    if problem == "refused":
        pinecone.failing_queries, pinecone.error_status = 1000, 403
    else:
        monkeypatch.setattr(pinecone, "_visible", lambda real=pinecone._visible: (real()[0], {}))
    started = time.monotonic()
    assert _upload("new") == 1
    assert time.monotonic() - started < 15


def test_hanging_searches_do_not_hold_up_uploads_beyond_the_limit(pinecone, monkeypatch):
    monkeypatch.setattr(vector_store.pinecone_writes, "MAX_WAIT_SECONDS", 1.0)
    pinecone.hold = "topK"
    started, uploaded = time.monotonic(), []
    threads = [threading.Thread(target=lambda n=n: uploaded.append(_upload("new", source=f"{n}.md"))) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert uploaded == [1] * 4
    assert time.monotonic() - started < 3


def test_a_slow_upload_does_not_hold_up_another(pinecone):
    pinecone.hold = "slow text"
    slow = threading.Thread(target=_upload, args=("slow text",), kwargs={"source": "slow.md"})
    slow.start()
    assert pinecone.holding.wait(timeout=10)
    started = time.monotonic()
    _upload("quick")
    assert time.monotonic() - started < 3
    assert _texts() == {"quick"}
    pinecone.released.set()
    slow.join()
    assert _texts() == {"quick", "slow text"}


def test_largest_openai_embeddings_fit_into_a_request(pinecone, monkeypatch):
    monkeypatch.setattr(vector_store, "get_embeddings", lambda: _PlainFloats(size=3072))
    vector_store.get_vector_store.cache_clear()
    # Text in other alphabets takes up to six bytes per character.
    assert _upload(*(f"{i} " + "ह" * 1000 for i in range(40))) == 40
