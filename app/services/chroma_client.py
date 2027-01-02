"""
A Chroma client whose searches and writes take turns.

Chroma 0.5 works out how many chunks to read from its index before it locks the index. If a write
moves chunks into the index at that moment, which happens about every 100 changes, the search can
miss them and even return nothing. Chroma 1.5 no longer does this, so this file can go after an
upgrade.

This works inside one process, and so does Chroma 0.5 with a local folder.
"""
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import chromadb
from chromadb.config import Settings


class _Turns:
    """Any number of searches at once, or one write. A search waits for one write at most."""

    def __init__(self) -> None:
        self._one_write = threading.Lock()
        self._changed = threading.Condition()
        self._write_pending = False  # waiting for its turn, or running
        self._writes = 0  # finished
        self._searches = 0  # running, or about to
        self._waiting = 0  # searches that came while a write was pending

    @contextmanager
    def search(self) -> Iterator[None]:
        with self._changed:
            if self._write_pending:  # don't overtake it, or a stream of searches could block it forever
                self._waiting += 1
                this_write = self._writes
                try:
                    self._changed.wait_for(lambda: self._writes > this_write)
                except BaseException:  # Ctrl-C
                    if self._writes > this_write:  # already counted as running
                        self._searches -= 1
                        self._changed.notify_all()
                    else:
                        self._waiting -= 1
                    raise
            else:
                self._searches += 1
        try:
            yield
        finally:
            with self._changed:
                self._searches -= 1
                self._changed.notify_all()

    @contextmanager
    def write(self) -> Iterator[None]:
        with self._one_write:
            try:
                with self._changed:
                    self._write_pending = True
                    self._changed.wait_for(lambda: self._searches == 0)
                yield
            finally:
                with self._changed:
                    self._write_pending = False
                    self._writes += 1
                    # These run now. The next write waits for them, even if it comes before they wake up.
                    self._searches, self._waiting = self._searches + self._waiting, 0
                    self._changed.notify_all()


# Shared by all clients, because clients for the same folder share one index, and two requests that
# arrive first at the same time can each create a client.
_turns = _Turns()


class _Collection:
    """A Chroma collection. Callers pass embeddings in, so computing them doesn't take up a turn."""

    def __init__(self, collection: Any) -> None:
        self._collection = collection

    def __getattr__(self, name: str) -> Any:
        return getattr(self._collection, name)

    def query(self, *args: Any, **kwargs: Any) -> Any:
        with _turns.search():
            return self._collection.query(*args, **kwargs)

    def add(self, *args: Any, **kwargs: Any) -> Any:
        with _turns.write():
            return self._collection.add(*args, **kwargs)

    def update(self, *args: Any, **kwargs: Any) -> Any:
        with _turns.write():
            return self._collection.update(*args, **kwargs)

    def upsert(self, *args: Any, **kwargs: Any) -> Any:
        with _turns.write():
            return self._collection.upsert(*args, **kwargs)

    def delete(self, *args: Any, **kwargs: Any) -> Any:
        with _turns.write():
            return self._collection.delete(*args, **kwargs)


class ChromaClient:
    """Like chromadb.PersistentClient, but searches and writes take turns."""

    def __init__(self, path: str) -> None:
        self._client = chromadb.Client(Settings(is_persistent=True, persist_directory=path))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def get_collection(self, *args: Any, **kwargs: Any) -> Any:
        return _Collection(self._client.get_collection(*args, **kwargs))

    def get_or_create_collection(self, *args: Any, **kwargs: Any) -> Any:
        return _Collection(self._client.get_or_create_collection(*args, **kwargs))
