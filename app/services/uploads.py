"""
Records which upload of each document is current, in a small SQLite table.

A new version of a document is written next to the old one, which searches keep using until the
switch: one transaction that makes the new upload current. Each upload is in one of these states:

- pending:  its chunks are being stored, or it crashed before the switch
- current:  searches use it; a document has at most one
- replaced: a newer upload took over, or it failed; its chunks are deleted after a grace period
- deleted:  its chunks were deleted; kept for a day, in case some of them turn up late

Deleting a document is recorded as an upload without chunks that becomes current.

The table only decides which *version* of a document is shown. Keeping tenants apart is the job of
the tenant filter on every search, which doesn't depend on it. Tenants and documents are stored as
hashes, because names can be long and can be confidential.
"""
import hashlib
import threading
import time
from collections.abc import Collection, Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional

from sqlalchemy import (
    URL,
    Column,
    Connection,
    Engine,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    and_,
    create_engine,
    delete,
    func,
    insert,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.schema import CreateIndex, CreateTable

# Searches that started before a switch may still be reading the old chunks.
GRACE_SECONDS = 60.0
# A pending upload without progress for this long has crashed.
STALLED_SECONDS = 60 * 60.0
# A write or delete can take effect late. Until then, the table still has to know the upload.
KEEP_DELETED_SECONDS = 24 * 60 * 60.0
# Backends limit the size of a filter. Searches also check every result, so a cut-off list is safe.
MAX_HIDDEN = 1000
_QUERY_BATCH = 500
_SETUP_SECONDS = 30.0

PENDING, CURRENT, REPLACED, DELETED = "pending", "current", "replaced", "deleted"

_metadata = MetaData()
_uploads = Table(
    "uploads", _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),  # the order in which uploads started
    Column("batch", String(64), nullable=False),  # documents uploaded together switch together
    Column("store", String(255), nullable=False),
    Column("tenant", String(64), nullable=False),
    Column("document", String(64), nullable=False),
    Column("upload_id", String(64), nullable=False),
    Column("first_chunk", Integer, nullable=False),  # not 0 for some uploads made by v1.1
    Column("chunks", Integer, nullable=False),
    Column("state", String(10), nullable=False),
    Column("changed_at", Float, nullable=False),
    sqlite_autoincrement=True,  # never reuse an id, or the order would be wrong
)
_indexes = [
    Index("one_current_upload_per_document", _uploads.c.store, _uploads.c.document, unique=True,
          sqlite_where=_uploads.c.state == CURRENT),
    Index("uploads_by_document", _uploads.c.store, _uploads.c.document),
    Index("uploads_by_tenant", _uploads.c.store, _uploads.c.tenant, _uploads.c.state),
    Index("uploads_by_batch", _uploads.c.batch),
]
_select_upload = select(_uploads.c.id, _uploads.c.document, _uploads.c.upload_id,
                        _uploads.c.first_chunk, _uploads.c.chunks, _uploads.c.state)


class UploadInterrupted(RuntimeError):
    """The upload made no progress for so long that it was given up."""


class Upload(NamedTuple):
    id: int
    document: str
    upload_id: str
    first_chunk: int
    chunks: int
    state: str


def _now() -> float:
    return time.time()


def _tenant_key(tenant_id: str) -> str:
    return hashlib.sha256(tenant_id.encode()).hexdigest()


_engine_lock = threading.Lock()


def _engine(path: Path) -> Engine:
    with _engine_lock:  # lru_cache alone lets two threads open the same new file at once
        return _open(path)


@lru_cache
def _open(path: Path) -> Engine:
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(URL.create("sqlite", database=str(path)), connect_args={"timeout": 30})
    give_up_at = time.monotonic() + _SETUP_SECONDS
    while True:
        try:
            _set_up(engine)
            return engine
        except OperationalError as exc:
            # Another process is setting up the same new file. SQLite doesn't always wait for that.
            if "locked" not in str(exc) or time.monotonic() > give_up_at:
                raise
            time.sleep(0.05)


def _set_up(engine: Engine) -> None:
    with engine.connect() as db:
        db.execute(text("PRAGMA journal_mode=WAL"))  # lets searches read during writes; stored in the file
    with engine.begin() as db:
        db.execute(CreateTable(_uploads, if_not_exists=True))
        for index in _indexes:
            db.execute(CreateIndex(index, if_not_exists=True))


class UploadTable:
    """The uploads of one vector store (a Chroma collection or a Pinecone index)."""

    def __init__(self, path: Path, store: str):
        self._engine = _engine(path)
        self._store = store

    def start(self, batch: str, tenant_id: str, documents: Mapping[str, tuple[str, int]]) -> None:
        """Record a new upload before any chunk is stored. `documents` maps each to (upload id, chunk count)."""
        rows = [{"batch": batch, "store": self._store, "tenant": _tenant_key(tenant_id), "document": document,
                 "upload_id": upload_id, "first_chunk": 0, "chunks": chunks, "state": PENDING, "changed_at": _now()}
                for document, (upload_id, chunks) in documents.items()]
        with self._engine.begin() as db:
            db.execute(insert(_uploads), rows)

    def keep_alive(self, batch: str) -> None:
        """Show that the upload is still making progress."""
        with self._engine.begin() as db:
            self._touch(db, batch)

    def switch(self, batch: str, untracked: Collection[tuple[str, str, int, int]] = (),
               requested_after: Optional[int] = None) -> None:
        """Make every document of the batch current at once, unless a newer upload already is.

        `requested_after` is what `last_started` returned when the upload was requested. Documents
        that were deleted since then stay deleted.

        `untracked` are older uploads found in the vector store, as (document, upload id, first
        chunk, chunk count). Those the table doesn't know yet are recorded as replaced in the same step.
        """
        with self._engine.begin() as db:
            self._touch(db, batch)  # writing first takes SQLite's write lock before anything is read
            mine = db.execute(select(_uploads.c.id, _uploads.c.document, _uploads.c.tenant)
                              .where(_uploads.c.batch == batch, _uploads.c.state == PENDING)).all()
            for row in mine:
                self._make_current(db, row.id, row.document, row.id if requested_after is None else requested_after)
            tenants = {row.document: row.tenant for row in mine}
            # Compare pairs: v1.1 gave all documents that were uploaded together the same upload id.
            known = {(upload.document, upload.upload_id) for upload in self._uploads_of(db, tenants)}
            rows = [{"batch": batch, "store": self._store, "tenant": tenants[document], "document": document,
                     "upload_id": upload_id, "first_chunk": first_chunk, "chunks": chunks, "state": REPLACED,
                     "changed_at": _now()}
                    for document, upload_id, first_chunk, chunks in untracked
                    if document in tenants and (document, upload_id) not in known]
            if rows:
                db.execute(insert(_uploads), rows)

    def _make_current(self, db: Connection, row_id: int, document: str, requested_after: int) -> None:
        mine = (_uploads.c.store == self._store, _uploads.c.document == document)
        current = _uploads.c.state == CURRENT
        newer_upload = and_(current, _uploads.c.id > row_id)
        # In any state, because an upload that came after the delete may be current by now.
        later_delete = and_(_uploads.c.chunks == 0, _uploads.c.id > requested_after)
        newer = db.execute(select(_uploads.c.id).where(*mine, or_(newer_upload, later_delete))).first()
        if not newer:
            db.execute(update(_uploads).where(*mine, current).values(state=REPLACED, changed_at=_now()))
        db.execute(update(_uploads).where(_uploads.c.id == row_id)
                   .values(state=REPLACED if newer else CURRENT, changed_at=_now()))

    def _touch(self, db: Connection, batch: str) -> None:
        pending = (_uploads.c.batch == batch, _uploads.c.state == PENDING)
        if db.execute(update(_uploads).where(*pending).values(changed_at=_now())).rowcount == 0:
            raise UploadInterrupted("The upload took too long and was given up")

    def abandon(self, batch: str) -> None:
        """Give up a failed upload. Its chunks stay hidden until they are deleted."""
        with self._engine.begin() as db:
            db.execute(update(_uploads).where(_uploads.c.batch == batch, _uploads.c.state == PENDING)
                       .values(state=REPLACED, changed_at=_now()))

    def last_started(self) -> int:
        """The id of the newest upload. Uploads that start later get a higher one."""
        with self._engine.connect() as db:
            return db.execute(select(func.max(_uploads.c.id))).scalar() or 0

    def hidden(self, tenant_id: str, first: Iterable[str] = ()) -> list[str]:
        """Ids of the tenant's uploads that searches should leave out, newest first.

        At most MAX_HIDDEN are returned. Those in `first` come before the others, if they are
        still hidden. Deleted uploads are only included if they are in `first`.
        """
        asked_for = _uploads.c.upload_id.in_(list(first))
        query = (select(_uploads.c.upload_id)
                 .where(_uploads.c.store == self._store, _uploads.c.tenant == _tenant_key(tenant_id),
                        or_(_uploads.c.state.in_((PENDING, REPLACED)), and_(_uploads.c.state == DELETED, asked_for)))
                 .order_by(asked_for.desc(), _uploads.c.id.desc())
                 .limit(MAX_HIDDEN))
        with self._engine.connect() as db:
            return list(db.execute(query).scalars())

    def current(self, documents: Iterable[str]) -> dict[str, str]:
        """The current upload id of each of these documents that has one."""
        return {u.document: u.upload_id for u in self.uploads_of(documents).values() if u.state == CURRENT}

    def uploads_of(self, documents: Iterable[str]) -> dict[str, Upload]:
        """All recorded uploads of these documents, by upload id."""
        with self._engine.connect() as db:
            return {upload.upload_id: upload for upload in self._uploads_of(db, documents)}

    def _uploads_of(self, db: Connection, documents: Iterable[str]) -> list[Upload]:
        wanted, found = sorted(set(documents)), []
        for start in range(0, len(wanted), _QUERY_BATCH):
            rows = db.execute(_select_upload.where(_uploads.c.store == self._store,
                                                   _uploads.c.document.in_(wanted[start:start + _QUERY_BATCH])))
            found += [Upload(*row) for row in rows]
        return found

    def expired(self) -> list[Upload]:
        """Uploads whose chunks should be deleted now. Also gives up uploads that crashed."""
        mine = _uploads.c.store == self._store
        with self._engine.begin() as db:
            db.execute(update(_uploads)
                       .where(mine, _uploads.c.state == PENDING, _uploads.c.changed_at < _now() - STALLED_SECONDS)
                       .values(state=REPLACED, changed_at=_now()))
            replaced = and_(_uploads.c.state == REPLACED, _uploads.c.changed_at < _now() - GRACE_SECONDS)
            deleted = and_(_uploads.c.state == DELETED, _uploads.c.changed_at < _now() - KEEP_DELETED_SECONDS)
            rows = db.execute(_select_upload.where(mine, or_(replaced, deleted)).order_by(_uploads.c.id)).all()
        return [Upload(*row) for row in rows]

    def has_replaced(self) -> bool:
        """Whether any upload is waiting to be deleted."""
        query = select(_uploads.c.id).where(_uploads.c.store == self._store, _uploads.c.state == REPLACED).limit(1)
        with self._engine.connect() as db:
            return db.execute(query).first() is not None

    def chunks_deleted(self, upload: Upload) -> None:
        """Record that an expired upload's chunks were deleted. The second time, forget the upload."""
        with self._engine.begin() as db:
            if upload.state == DELETED:
                db.execute(delete(_uploads).where(_uploads.c.id == upload.id))
            else:
                db.execute(update(_uploads).where(_uploads.c.id == upload.id)
                           .values(state=DELETED, changed_at=_now()))
