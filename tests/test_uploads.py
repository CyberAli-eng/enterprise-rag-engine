"""The table that records which upload of a document is current."""
import sqlite3
import threading

import pytest

from app.services import uploads
from app.services.uploads import UploadInterrupted, UploadTable


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(uploads, "_now", lambda: now[0])
    return now


@pytest.fixture
def table(tmp_path, clock):
    return UploadTable(tmp_path / "data" / "uploads.db", "chroma:docs")


def _start(table, batch, document="leave", tenant="acme"):
    table.start(batch, tenant, {document: (f"{batch}-id", 1)})


def test_an_upload_is_hidden_until_the_switch(table):
    _start(table, "one")
    assert table.hidden("acme") == ["one-id"]
    table.switch("one")
    assert table.hidden("acme") == []
    assert table.current(["leave"]) == {"leave": "one-id"}


def test_the_switch_hides_the_previous_upload(table):
    for batch in ("one", "two"):
        _start(table, batch)
        table.switch(batch)
    assert table.hidden("acme") == ["one-id"]
    assert table.current(["leave"]) == {"leave": "two-id"}


def test_an_older_upload_that_finishes_last_does_not_win(table):
    _start(table, "older")
    _start(table, "newer")
    table.switch("newer")
    table.switch("older")
    assert table.current(["leave"]) == {"leave": "newer-id"}
    assert table.hidden("acme") == ["older-id"]


def test_all_documents_of_a_batch_switch_together(table):
    table.start("batch", "acme", {"a": ("a-id", 1), "b": ("b-id", 2)})
    assert table.current(["a", "b"]) == {}
    table.switch("batch")
    assert table.current(["a", "b"]) == {"a": "a-id", "b": "b-id"}


def test_a_failed_upload_stays_hidden_and_keeps_the_current_one(table):
    _start(table, "one")
    table.switch("one")
    _start(table, "broken")
    table.abandon("broken")
    assert table.current(["leave"]) == {"leave": "one-id"}
    assert table.hidden("acme") == ["broken-id"]


def test_tenants_and_stores_do_not_see_each_others_uploads(table, tmp_path):
    _start(table, "one")
    other_store = UploadTable(tmp_path / "data" / "uploads.db", "chroma:other")
    assert table.hidden("globex") == []
    assert other_store.hidden("acme") == []
    table.switch("one")
    assert other_store.current(["leave"]) == {}


def test_replaced_uploads_expire_after_the_grace_period(table, clock):
    for batch in ("one", "two"):
        _start(table, batch)
        table.switch(batch)
    assert table.expired() == []
    clock[0] += uploads.GRACE_SECONDS + 1
    (old,) = table.expired()
    assert (old.document, old.upload_id, old.chunks) == ("leave", "one-id", 1)
    table.chunks_deleted(old)
    assert table.expired() == [] and table.hidden("acme") == []


def test_a_deleted_upload_stays_known_for_a_day_and_is_deleted_twice(table, clock):
    _start(table, "broken")
    table.abandon("broken")
    clock[0] += uploads.GRACE_SECONDS + 1
    table.chunks_deleted(*table.expired())
    assert table.uploads_of(["leave"])["broken-id"].state == uploads.DELETED
    assert table.hidden("acme", first=["broken-id"]) == ["broken-id"]
    clock[0] += uploads.KEEP_DELETED_SECONDS + 1
    table.chunks_deleted(*table.expired())
    assert table.uploads_of(["leave"]) == {} and table.expired() == []


def test_the_switch_also_replaces_uploads_found_in_the_store(table):
    _start(table, "one")
    table.switch("one")
    _start(table, "running")
    _start(table, "two")
    table.switch("two", untracked=[("leave", "lost-id", 0, 3), ("leave", "running-id", 0, 1), ("leave", "one-id", 0, 1)])
    states = {upload_id: upload.state for upload_id, upload in table.uploads_of(["leave"]).items()}
    assert states == {"one-id": "replaced", "running-id": "pending", "two-id": "current", "lost-id": "replaced"}


def test_many_threads_can_open_a_new_table_at_once(tmp_path):
    ready, errors = threading.Barrier(6), []

    def open_all():
        for number in range(8):
            ready.wait()
            try:
                UploadTable(tmp_path / f"{number}.db", "chroma:docs").hidden("acme")
            except Exception as exc:  # noqa: BLE001 - reported by the assertion below
                errors.append(exc)

    threads = [threading.Thread(target=open_all) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []


def test_setup_waits_while_another_process_has_the_file_locked(tmp_path):
    path = tmp_path / "uploads.db"
    other = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    release = threading.Timer(0.5, other.execute, args=["COMMIT"])
    release.start()
    assert UploadTable(path, "chroma:docs").hidden("acme") == []
    release.join()
    other.close()


@pytest.mark.parametrize("folder", ["a%20b", "100% ours", "ümlaut & more"])
def test_unusual_folder_names_work(tmp_path, folder):
    path = tmp_path / folder / "uploads.db"
    assert UploadTable(path, "chroma:docs").hidden("acme") == []
    assert path.exists()


def test_an_upload_that_stopped_making_progress_is_given_up(table, clock):
    _start(table, "crashed")
    _start(table, "slow", document="other")
    clock[0] += uploads.STALLED_SECONDS - 1
    table.keep_alive("slow")
    clock[0] += 2
    assert table.expired() == []  # given up now, deleted only after the grace period
    clock[0] += uploads.GRACE_SECONDS + 1
    assert [u.upload_id for u in table.expired()] == ["crashed-id"]
    table.switch("slow")
    assert table.current(["other"]) == {"other": "slow-id"}


def test_an_upload_that_was_given_up_cannot_continue(table, clock):
    _start(table, "crashed")
    clock[0] += uploads.STALLED_SECONDS + 1
    table.expired()
    with pytest.raises(UploadInterrupted):
        table.keep_alive("crashed")
    with pytest.raises(UploadInterrupted):
        table.switch("crashed")
    assert table.current(["leave"]) == {}


def test_the_list_of_hidden_uploads_is_limited_but_keeps_the_ones_asked_for(table, monkeypatch):
    monkeypatch.setattr(uploads, "MAX_HIDDEN", 2)
    for batch in ("one", "two", "three", "four"):
        _start(table, batch)
    assert table.hidden("acme") == ["four-id", "three-id"]
    assert table.hidden("acme", first=["one-id"]) == ["one-id", "four-id"]
    table.switch("one")
    assert table.hidden("acme", first=["one-id"]) == ["four-id", "three-id"]


def test_simultaneous_switches_from_several_servers_leave_one_current_upload(table, tmp_path):
    servers = [UploadTable(tmp_path / "data" / "uploads.db", "chroma:docs") for _ in range(8)]
    for number, server in enumerate(servers):
        _start(server, f"batch{number}")
    ready, errors = threading.Barrier(len(servers)), []

    def switch(number, server):
        ready.wait()
        try:
            server.switch(f"batch{number}")
        except Exception as exc:  # noqa: BLE001 - reported by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=switch, args=pair) for pair in enumerate(servers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert table.current(["leave"]) == {"leave": "batch7-id"}
    assert len(table.hidden("acme")) == 7
