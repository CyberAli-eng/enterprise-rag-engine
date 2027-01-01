"""The server deletes replaced chunks by itself, even if nobody uploads anything again."""
import threading

import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import get_settings


@pytest.fixture
def table_path(monkeypatch, tmp_path):
    def use(path):
        monkeypatch.setenv("UPLOAD_TABLE_PATH", str(path))
        get_settings.cache_clear()

    yield use
    monkeypatch.undo()
    get_settings.cache_clear()


def test_server_cleans_up_regularly_and_survives_an_error(monkeypatch, tmp_path, table_path):
    table_path(tmp_path / "data" / "uploads.db")
    calls, ran_twice = [], threading.Event()

    def clean_up():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("connection lost")
        ran_twice.set()

    monkeypatch.setattr(main, "clean_up", clean_up)
    monkeypatch.setattr(main, "_CLEAN_UP_EVERY_SECONDS", 0.01)
    with TestClient(main.app):
        assert ran_twice.wait(timeout=10)
    assert (tmp_path / "data" / "uploads.db").exists()


def test_server_does_not_start_when_the_upload_table_cannot_be_used(tmp_path, table_path):
    (tmp_path / "file").write_text("not a folder")
    table_path(tmp_path / "file" / "uploads.db")
    with pytest.raises(RuntimeError, match="UPLOAD_TABLE_PATH"), TestClient(main.app):
        pass
