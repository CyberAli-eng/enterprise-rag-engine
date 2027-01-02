"""Uploading a new version of a document replaces the old one, inside one tenant only."""
import threading
import time

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import get_settings
from app.services import uploads, vector_store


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


def test_answers_can_be_traced_to_the_upload_they_came_from(store):
    first = store.add_documents(_docs("policy.md", "old 1", "old 2"), tenant_id="acme")
    second = store.add_documents(_docs("policy.md", "new 1", "new 2"), tenant_id="acme")
    other = store.add_documents(_docs("policy.md", "other"), tenant_id="globex")
    assert [first.chunks, second.chunks, other.chunks] == [2, 2, 1]
    assert len({stored.upload_ids["policy.md"] for stored in (first, second, other)}) == 3
    found = store.similarity_search("anything", k=10, tenant_id="acme")
    assert {doc.metadata["upload_id"] for doc in found} == {second.upload_ids["policy.md"]}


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


def test_upload_that_fails_halfway_keeps_only_the_old_version(store, monkeypatch):
    monkeypatch.setattr(store, "_WRITE_BATCH_SIZE", 2)
    store.add_documents(_docs("leave.md", "old 1", "old 2", "old 3"), tenant_id="acme")
    chroma = store.get_vector_store()
    real_add, calls = chroma.add_documents, []

    def fail_on_second_batch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("connection lost")
        return real_add(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(chroma, "add_documents", fail_on_second_batch)
        with pytest.raises(RuntimeError, match="connection lost"):
            store.add_documents(_docs("leave.md", "new 1", "new 2", "new 3"), tenant_id="acme")
    assert _texts(store, "acme") == {"old 1", "old 2", "old 3"}


def test_simultaneous_uploads_of_one_document_do_not_mix(store, monkeypatch):
    chroma = store.get_vector_store()
    real_add, both_started = chroma.add_documents, threading.Barrier(2)

    def slow_add(*args, **kwargs):
        try:
            both_started.wait(timeout=0.5)  # both uploads store their chunks at the same time
        except threading.BrokenBarrierError:
            pass
        return real_add(*args, **kwargs)

    monkeypatch.setattr(chroma, "add_documents", slow_add)
    uploads = [threading.Thread(target=store.add_documents, args=(_docs("leave.md", *texts), "acme"))
               for texts in (("a1", "a2", "a3"), ("b1",))]
    for upload in uploads:
        upload.start()
    for upload in uploads:
        upload.join()
    assert _texts(store, "acme") in ({"a1", "a2", "a3"}, {"b1"})


def _stored(store):
    """Everything in the vector store, including what searches must not show."""
    return sorted(store.get_vector_store().get()["documents"])


def _during_next_search(store, monkeypatch, action):
    """Run `action` after the next search has read the upload table, but before it reads the chunks."""
    chroma = store.get_vector_store()
    real_search, pending = chroma.similarity_search, [action]

    def search(*args, **kwargs):
        if pending:
            pending.pop()()
        return real_search(*args, **kwargs)

    monkeypatch.setattr(chroma, "similarity_search", search)


def test_document_replaced_during_a_search_is_found_in_one_version(store, monkeypatch):
    store.add_documents(_docs("leave.md", "old 1", "old 2"), tenant_id="acme")
    _during_next_search(store, monkeypatch,
                        lambda: store.add_documents(_docs("leave.md", "new 1", "new 2"), tenant_id="acme"))
    assert _texts(store, "acme") == {"new 1", "new 2"}


@pytest.mark.parametrize("old_has_upload_id", [True, False])
def test_upload_that_goes_live_between_two_tries_of_a_search_is_found(store, monkeypatch, old_has_upload_id):
    table, document = store._upload_table(), store._document_id("acme", "leave.md")
    store.add_documents(_docs("leave.md", "old"), tenant_id="acme")
    if not old_has_upload_id:  # a chunk from v1.1 that could not be deleted
        store.get_vector_store().add_documents(
            [Document(page_content="v1.1", metadata={"source": "leave.md", "tenant_id": "acme"})], ids=["v1.1"])

    def store_chunks_without_switching():
        table.start("batch", "acme", {document: ("new-id", 1)})
        new = Document(page_content="new", metadata={"source": "leave.md", "tenant_id": "acme", "upload_id": "new-id"})
        store.get_vector_store().add_documents([new], ids=[f"{document}#new-id-0"])

    _during_next_search(store, monkeypatch, store_chunks_without_switching)
    real_hidden, calls = uploads.UploadTable.hidden, []

    def hidden(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            table.switch("batch")
        return real_hidden(*args, **kwargs)

    monkeypatch.setattr(uploads.UploadTable, "hidden", hidden)
    assert _texts(store, "acme") == {"new"}


def test_document_replaced_during_every_try_is_still_found(store, monkeypatch):
    store.add_documents(_docs("leave.md", "v0 a", "v0 b"), tenant_id="acme")
    chroma = store.get_vector_store()
    real_search, versions = chroma.similarity_search, iter(range(1, 100))

    def search_then_replace(*args, **kwargs):
        found = real_search(*args, **kwargs)
        version = next(versions)
        store.add_documents(_docs("leave.md", f"v{version} a", f"v{version} b"), tenant_id="acme")
        return found

    monkeypatch.setattr(chroma, "similarity_search", search_then_replace)
    assert _texts(store, "acme") == {"v0 a", "v0 b"}


def test_unfinished_upload_is_invisible(store, monkeypatch):
    monkeypatch.setattr(store, "_WRITE_BATCH_SIZE", 1)
    chroma = store.get_vector_store()
    real_add, seen = chroma.add_documents, []

    def add_and_look(*args, **kwargs):
        result = real_add(*args, **kwargs)
        seen.append(_texts(store, "acme"))
        return result

    monkeypatch.setattr(chroma, "add_documents", add_and_look)
    store.add_documents(_docs("leave.md", "v1 a", "v1 b"), tenant_id="acme")
    store.add_documents(_docs("leave.md", "v2 a", "v2 b"), tenant_id="acme")
    assert seen == [set(), set(), {"v1 a", "v1 b"}, {"v1 a", "v1 b"}]


def _slow_searches(monkeypatch, pauses):
    """Make the next searches pause between reading the upload table and searching."""
    monkeypatch.setattr(vector_store, "_MAX_TRY_SECONDS", 0.2)
    chroma = type(vector_store.get_vector_store())
    search, calls = chroma.similarity_search, []

    def paused(self, *args, **kwargs):
        calls.append(1)
        if len(calls) <= pauses:
            time.sleep(0.3)
        return search(self, *args, **kwargs)

    monkeypatch.setattr(chroma, "similarity_search", paused)
    return calls


def test_document_is_found_when_its_old_chunks_are_deleted_during_a_slow_search(store, monkeypatch):
    store.add_documents(_docs("policy.md", "old"), tenant_id="acme")
    table, document = vector_store._upload_table(), vector_store._document_id("acme", "policy.md")
    # The new version is already being uploaded when the search reads the table, so the search leaves it out.
    table.start("batch", "acme", {document: ("new-upload", 1)})
    store.get_vector_store().add_documents(
        [Document(page_content="new", metadata={"source": "policy.md", "tenant_id": "acme", "upload_id": "new-upload"})],
        ids=[vector_store._chunk_id(document, "new-upload", 0)])
    _slow_searches(monkeypatch, pauses=1)

    def replace_and_clean_up():
        table.switch("batch")
        _clean_up_now(store, monkeypatch, store._upload_table_path())

    _during_next_search(store, monkeypatch, replace_and_clean_up)
    assert _texts(store, "acme") == {"new"}


def test_search_fails_instead_of_returning_too_little_when_it_is_always_too_slow(store, monkeypatch):
    store.add_documents(_docs("policy.md", "old"), tenant_id="acme")
    calls = _slow_searches(monkeypatch, pauses=100)
    with pytest.raises(vector_store.SearchTooSlowError):
        _texts(store, "acme")
    assert len(calls) == vector_store._SEARCH_ATTEMPTS


def test_old_chunks_are_deleted_only_after_the_grace_period(store, monkeypatch):
    # A search that started before the switch may still be reading them.
    store.add_documents(_docs("leave.md", "old"), tenant_id="acme")
    store.add_documents(_docs("leave.md", "new"), tenant_id="acme")
    store.clean_up()
    assert _stored(store) == ["new", "old"]
    monkeypatch.setattr(uploads, "GRACE_SECONDS", -1)
    store.clean_up()
    assert _stored(store) == ["new"]
    assert _texts(store, "acme") == {"new"}


def test_old_chunks_do_not_push_current_ones_out_of_the_results(store):
    store.add_documents(_docs("leave.md", *(f"old {i}" for i in range(30))), tenant_id="acme")
    store.add_documents(_docs("leave.md", "new 1", "new 2"), tenant_id="acme")
    found = store.similarity_search("leave", k=2, tenant_id="acme")
    assert {d.page_content for d in found} == {"new 1", "new 2"}


def test_losing_the_upload_table_does_not_lose_documents(store, monkeypatch, tmp_path):
    # Some hosts wipe the disk on restart while the chunks live on in Pinecone.
    store.add_documents(_docs("leave.md", "v1"), tenant_id="acme")
    monkeypatch.setattr(store, "_upload_table_path", lambda: tmp_path / "fresh" / "uploads.db")
    assert _texts(store, "acme") == {"v1"}
    store.add_documents(_docs("leave.md", "v2"), tenant_id="acme")
    assert _texts(store, "acme") == {"v2"}
    monkeypatch.setattr(uploads, "GRACE_SECONDS", -1)
    store.clean_up()
    assert _stored(store) == ["v2"]


def test_upload_from_a_server_with_its_own_table_is_visible(store, monkeypatch, tmp_path):
    # Such as the CLI on a laptop, writing to the Pinecone index the server uses.
    here, there = (lambda: tmp_path / "here.db"), (lambda: tmp_path / "there.db")
    monkeypatch.setattr(store, "_upload_table_path", here)
    store.add_documents(_docs("leave.md", "v1"), tenant_id="acme")
    monkeypatch.setattr(store, "_upload_table_path", there)
    store.add_documents(_docs("leave.md", "v2"), tenant_id="acme")
    monkeypatch.setattr(store, "_upload_table_path", here)
    assert _texts(store, "acme") == {"v1", "v2"}  # both, until the other server deletes the old one
    _clean_up_now(store, monkeypatch, there())
    monkeypatch.setattr(store, "_upload_table_path", here)
    assert _texts(store, "acme") == {"v2"}


def _clean_up_now(store, monkeypatch, *tables):
    monkeypatch.setattr(uploads, "GRACE_SECONDS", -1)
    for path in tables:
        monkeypatch.setattr(store, "_upload_table_path", lambda path=path: path)
        store.clean_up()


@pytest.mark.parametrize("other_uploads_during", ["the first batch", "the switch"])
def test_overlapping_uploads_with_separate_tables_keep_a_complete_version(
        store, monkeypatch, tmp_path, other_uploads_during):
    monkeypatch.setattr(store, "_WRITE_BATCH_SIZE", 2)
    here, there = tmp_path / "here.db", tmp_path / "there.db"
    monkeypatch.setattr(store, "_upload_table_path", lambda: here)
    method = "keep_alive" if other_uploads_during == "the first batch" else "switch"
    real, pending = getattr(uploads.UploadTable, method), [1]

    def other_server_uploads_first(*args, **kwargs):
        if pending:
            pending.pop()
            with monkeypatch.context() as m:
                m.setattr(store, "_upload_table_path", lambda: there)
                store.add_documents(_docs("leave.md", "b1", "b2", "b3"), tenant_id="acme")
        return real(*args, **kwargs)

    monkeypatch.setattr(uploads.UploadTable, method, other_server_uploads_first)
    store.add_documents(_docs("leave.md", "a1", "a2", "a3"), tenant_id="acme")
    _clean_up_now(store, monkeypatch, here, there)
    for path in (here, there):
        monkeypatch.setattr(store, "_upload_table_path", lambda path=path: path)
        assert _texts(store, "acme") >= {"b1", "b2", "b3"}


def test_script_with_its_own_table_leaves_only_the_newest_version(store, monkeypatch, tmp_path):
    monkeypatch.setattr(store, "_upload_table_path", lambda: tmp_path / "script.db")
    waits = []
    monkeypatch.setattr(store.time, "sleep", lambda seconds: (waits.append(seconds),
                                                              monkeypatch.setattr(uploads, "GRACE_SECONDS", -1)))
    store.add_documents(_docs("leave.md", "v1"), tenant_id="acme")
    store.wait_and_clean_up()
    assert waits == []  # nothing was replaced
    store.add_documents(_docs("leave.md", "v2"), tenant_id="acme")
    store.wait_and_clean_up()
    assert waits == [61.0]
    monkeypatch.setattr(store, "_upload_table_path", lambda: tmp_path / "server.db")
    assert _texts(store, "acme") == {"v2"}


def test_chunks_that_arrive_after_their_upload_was_given_up_stay_hidden(store, monkeypatch):
    store.add_documents(_docs("leave.md", "good"), tenant_id="acme")
    chroma = store.get_vector_store()
    real_add = chroma.add_documents

    def stall(*args, **kwargs):
        with monkeypatch.context() as m:
            m.setattr(uploads, "STALLED_SECONDS", -1)
            m.setattr(uploads, "GRACE_SECONDS", -1)
            store.clean_up()
        return real_add(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(chroma, "add_documents", stall)
        with pytest.raises(uploads.UploadInterrupted):
            store.add_documents(_docs("leave.md", "late"), tenant_id="acme")
    assert _stored(store) == ["good", "late"]
    assert _texts(store, "acme") == {"good"}
    monkeypatch.setattr(uploads, "KEEP_DELETED_SECONDS", -1)
    store.clean_up()
    assert _stored(store) == ["good"]


def test_one_upload_that_cannot_be_deleted_does_not_keep_the_others(store, monkeypatch):
    for name in ("a.md", "b.md"):
        store.add_documents(_docs(name, f"{name} old"), tenant_id="acme")
        store.add_documents(_docs(name, f"{name} new"), tenant_id="acme")
    chroma, first = store.get_vector_store(), store._document_id("acme", "a.md")
    real_delete = chroma.delete

    def delete(ids, **kwargs):
        if ids[0].startswith(first):
            raise RuntimeError("connection lost")
        return real_delete(ids=ids, **kwargs)

    monkeypatch.setattr(chroma, "delete", delete)
    monkeypatch.setattr(uploads, "GRACE_SECONDS", -1)
    store.clean_up()
    assert _stored(store) == ["a.md new", "a.md old", "b.md new"]


def test_search_during_the_first_upload_after_an_upgrade_finds_the_document(store, monkeypatch):
    document = store._document_id("acme", "leave.md")
    old = Document(page_content="v1.1", metadata={"source": "leave.md", "tenant_id": "acme"})
    store.get_vector_store().add_documents([old], ids=[f"{document}#{'0' * 32}-0"])
    real_hidden, pending = uploads.UploadTable.hidden, [1]

    def hidden_then_switch(self, *args, **kwargs):
        if not pending:
            return real_hidden(self, *args, **kwargs)
        pending.pop()
        real_switch, seen = uploads.UploadTable.switch, []

        def switch(table, *switch_args, **switch_kwargs):
            seen.append(real_hidden(self, *args, **kwargs))  # the search reads the table just before the switch
            return real_switch(table, *switch_args, **switch_kwargs)

        with monkeypatch.context() as m:
            m.setattr(uploads.UploadTable, "switch", switch)
            store.add_documents(_docs("leave.md", "v1.2"), tenant_id="acme")
        return seen[0]

    monkeypatch.setattr(uploads.UploadTable, "hidden", hidden_then_switch)
    assert _texts(store, "acme") in ({"v1.1"}, {"v1.2"})


def test_chunks_from_v1_1_stay_searchable_until_replaced(store, monkeypatch):
    # v1.1 put the upload in the chunk's id, but not in its metadata.
    old = [Document(page_content=f"v1.1 {i}", metadata={"source": "leave.md", "tenant_id": "acme"}) for i in range(8)]
    document = store._document_id("acme", "leave.md")
    store.get_vector_store().add_documents(old, ids=[f"{document}#{'0' * 32}-{i}" for i in range(8)])
    assert len(_texts(store, "acme")) == 8
    store.add_documents(_docs("leave.md", "v1.2"), tenant_id="acme")
    assert _texts(store, "acme") == {"v1.2"}
    monkeypatch.setattr(uploads, "GRACE_SECONDS", -1)
    store.clean_up()
    assert _stored(store) == ["v1.2"]


def _store_like_v1_1(store, batch, texts):
    """v1.1 gave all documents of one batch the same upload id and counted their chunks on."""
    chunks = [(source, text) for source, doc_texts in texts.items() for text in doc_texts]
    store.get_vector_store().add_documents(
        [Document(page_content=text, metadata={"source": source, "tenant_id": "acme"}) for source, text in chunks],
        ids=[f"{store._document_id('acme', source)}#{batch * 32}-{i}" for i, (source, _) in enumerate(chunks)])


class _OldTextMatchesBest(DeterministicFakeEmbedding):
    def embed_query(self, text):
        return [0.0] * self.size

    def embed_documents(self, texts):
        return [[0.01 if text.startswith("old") else 1.0] * self.size for text in texts]


def test_search_after_replacing_many_documents_from_v1_1_returns_enough(store, monkeypatch):
    monkeypatch.setattr(store, "get_embeddings", lambda: _OldTextMatchesBest(size=64))
    names = [f"{i}.md" for i in range(40)]
    _store_like_v1_1(store, "a", {name: [f"old {name}"] for name in names})
    store.add_documents([d for name in names for d in _docs(name, f"new {name}")], tenant_id="acme")
    found = store.similarity_search("leave", k=5, tenant_id="acme")
    assert len(found) == 5 and all(d.page_content.startswith("new") for d in found)


def test_cleaning_up_after_v1_1_only_deletes_each_documents_own_chunks(store, monkeypatch):
    names = [f"{i}.md" for i in range(10)]
    _store_like_v1_1(store, "a", {name: ["old 1", "old 2"] for name in names})
    store.add_documents([d for name in names for d in _docs(name, "new")], tenant_id="acme")
    asked_for = []
    real_delete = store._delete
    monkeypatch.setattr(store, "_delete", lambda s, ids: (asked_for.extend(ids), real_delete(s, ids)))
    monkeypatch.setattr(uploads, "GRACE_SECONDS", -1)
    store.clean_up()
    assert len(asked_for) == 20
    assert _stored(store) == ["new"] * 10


def test_documents_that_shared_an_upload_in_v1_1_are_all_deleted(store, monkeypatch):
    _store_like_v1_1(store, "a", {"a.md": ["old a"], "b.md": ["old b"]})
    store.add_documents(_docs("a.md", "new a"), tenant_id="acme")
    store.add_documents(_docs("a.md", "newer a") + _docs("b.md", "new b"), tenant_id="acme")
    monkeypatch.setattr(uploads, "GRACE_SECONDS", -1)
    store.clean_up()
    assert _stored(store) == ["new b", "newer a"]


def test_upload_stopped_with_ctrl_c_is_given_up_at_once(store, monkeypatch):
    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(store.get_vector_store(), "add_documents", stop)
    with pytest.raises(KeyboardInterrupt):
        store.add_documents(_docs("leave.md", "new"), tenant_id="acme")
    assert store._upload_table().has_replaced()


def test_untracked_old_chunks_that_could_not_be_deleted_stay_hidden(store, monkeypatch):
    old = [Document(page_content=f"legacy {i}", metadata={"source": "leave.md", "tenant_id": "acme"}) for i in range(8)]
    store.get_vector_store().add_documents(old)

    def broken(*args, **kwargs):
        raise RuntimeError("connection lost")

    with monkeypatch.context() as m:
        m.setattr(store.get_vector_store(), "delete", broken)
        assert store.add_documents(_docs("leave.md", "new"), tenant_id="acme").chunks == 1
    assert len(_stored(store)) == 9
    assert [d.page_content for d in store.similarity_search("leave", k=1, tenant_id="acme")] == ["new"]


def test_cleaning_up_removes_what_a_failed_upload_left_behind(store, monkeypatch):
    test_upload_that_fails_halfway_keeps_only_the_old_version(store, monkeypatch)
    assert _stored(store) == ["new 1", "new 2", "old 1", "old 2", "old 3"]
    monkeypatch.setattr(uploads, "GRACE_SECONDS", -1)
    store.clean_up()
    assert _stored(store) == ["old 1", "old 2", "old 3"]


def test_upload_larger_than_chromas_batch_limit(store):
    limit = store.get_vector_store()._client.get_max_batch_size()
    chunks = _docs("big.txt", *(f"chunk {i}" for i in range(limit + 1)))
    assert store.add_documents(chunks, tenant_id="acme").chunks == limit + 1
    store.add_documents(_docs("big.txt", "small now"), tenant_id="acme")
    assert _texts(store, "acme") == {"small now"}
