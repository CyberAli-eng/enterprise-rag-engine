"""
Vector store abstraction.

`VECTOR_STORE` selects the backend:
- "chroma"   -> Local, disk-persisted, zero external dependency. Ideal for
                a free-tier demo deployment (Render/Railway) and for local
                development.
- "pinecone" -> Managed, cloud-native vector DB. What you'd actually reach
                for once document volume / concurrency justify it. Namespace
                support here doubles as a per-tenant isolation mechanism,
                which matters for "connect corporate data securely".

Both are wrapped behind the same interface (`get_vector_store`,
`add_documents`, `similarity_search`) so the rest of the app never branches
on which one is active.
"""
import hashlib
import json
import logging
import time
import uuid
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from app.config import get_settings
from app.services import pinecone_writes, uploads
from app.services.embeddings import get_embeddings
from app.services.uploads import CURRENT, DELETED, MAX_HIDDEN, PENDING, UploadTable

logger = logging.getLogger(__name__)

# Below every backend's limit (Chroma's depends on the SQLite build and can be as low as 166).
_WRITE_BATCH_SIZE = 100

# A search that finds chunks it must not show leaves them out and tries again.
# Each try asks for more results, because it may find even more of them.
_SEARCH_ATTEMPTS = 4
_MORE_PER_ATTEMPT = 4
_MAX_RESULTS = 1000
# A try that takes longer starts over, because replaced chunks may be deleted while it still needs them.
_MAX_TRY_SECONDS = uploads.GRACE_SECONDS / 2


class SearchTooSlowError(RuntimeError):
    """Raised when every try took so long that documents could be missing from the results."""


class Stored(NamedTuple):
    chunks: int
    upload_ids: dict[str, str]  # by source; search results carry the same id


class MissingTenantError(ValueError):
    """Raised when documents would be stored or searched without a tenant."""


@lru_cache
def get_vector_store() -> VectorStore:
    settings = get_settings()
    embeddings = get_embeddings()

    if settings.vector_store == "pinecone":
        return _get_pinecone_store(embeddings)

    return _get_chroma_store(embeddings)


def _get_chroma_store(embeddings) -> VectorStore:
    from langchain_chroma import Chroma

    from app.services.chroma_client import ChromaClient

    return Chroma(
        collection_name=get_settings().chroma_collection,
        embedding_function=embeddings,
        client=ChromaClient(get_settings().chroma_persist_dir),  # type: ignore[arg-type]
    )


def _get_pinecone_store(embeddings) -> VectorStore:
    from langchain_pinecone import PineconeVectorStore
    from pinecone import Pinecone

    index = _get_pinecone_index()
    settings = get_settings()
    if settings.pinecone_api_key:
        description = Pinecone(api_key=settings.pinecone_api_key).describe_index(settings.pinecone_index)
        index_dimension = (
            description.dimension if hasattr(description, "dimension") else description["dimension"]
        )
        embedding_dimension = len(embeddings.embed_query("dimension check"))
        if index_dimension is not None and index_dimension != embedding_dimension:
            raise ValueError(
                f"Pinecone index '{settings.pinecone_index}' has dimension {index_dimension}, "
                f"but the configured embedding model produces dimension {embedding_dimension}. "
                "Either configure the matching embedding model for this index, or create a new "
                "Pinecone index and ingest your documents again."
            )

    return PineconeVectorStore(index=index, embedding=embeddings)


@lru_cache
def _get_pinecone_index():
    """The Pinecone index client, creating the index on first use."""
    from pinecone import Pinecone, ServerlessSpec

    settings = get_settings()
    if not settings.pinecone_api_key:
        raise RuntimeError("VECTOR_STORE=pinecone requires PINECONE_API_KEY to be set")

    pc = Pinecone(api_key=settings.pinecone_api_key)
    existing = [idx["name"] for idx in pc.list_indexes()]
    if settings.pinecone_index not in existing:
        pc.create_index(
            name=settings.pinecone_index,
            # Runs the model once, which also covers models whose size isn't documented.
            dimension=len(get_embeddings().embed_query("dimension check")),
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )

    return pc.Index(settings.pinecone_index, pool_threads=pinecone_writes.POOL_THREADS)


def _checked_tenant(tenant_id: str) -> str:
    if not tenant_id or not tenant_id.strip():
        raise MissingTenantError("tenant_id is required to store or search documents")
    return tenant_id


def _document_id(tenant_id: str, source: str) -> str:
    # JSON keeps the pair unambiguous: ("a", "b/c") and ("a/b", "c") must not collide.
    return hashlib.sha256(json.dumps([tenant_id, source]).encode()).hexdigest()[:32]


def _chunk_id(document: str, upload_id: str, number: int) -> str:
    return f"{document}#{upload_id}-{number}"


def _group_by_upload(chunk_ids: set[str]) -> tuple[list[tuple[str, str, int, int]], list[str]]:
    """Split chunk ids into uploads, as (document, upload id, first chunk, chunk count), and ids from before v1.1."""
    numbers: dict[tuple[str, str], list[int]] = {}
    random_ids = []
    for chunk_id in sorted(chunk_ids):
        document, _, rest = chunk_id.partition("#")
        upload_id, _, number = rest.rpartition("-")
        if upload_id and number.isdecimal():
            # These don't always start at 0: v1.1 counted on through all documents uploaded together.
            numbers.setdefault((document, upload_id), []).append(int(number))
        else:
            random_ids.append(chunk_id)
    return [(document, upload_id, min(found), max(found) - min(found) + 1)
            for (document, upload_id), found in numbers.items()], random_ids


def _upload_table_path() -> Path:
    settings = get_settings()
    return Path(settings.upload_table_path or Path(settings.chroma_persist_dir) / "uploads.db").resolve()


def _upload_table() -> UploadTable:
    settings = get_settings()
    name = settings.pinecone_index if settings.vector_store == "pinecone" else settings.chroma_collection
    return UploadTable(_upload_table_path(), f"{settings.vector_store}:{name}")


def _existing_chunk_ids(store: VectorStore, tenant_id: str, source: str) -> set[str]:
    """Ids of all chunks stored for one document of one tenant, from any upload."""
    if get_settings().vector_store == "pinecone":
        # Serverless indexes can list ids by prefix but can't filter deletes by metadata.
        pages = _get_pinecone_index().list(prefix=f"{_document_id(tenant_id, source)}#")
        return {chunk_id for page in pages for chunk_id in page}
    where = {"$and": [{"tenant_id": tenant_id}, {"source": source}]}
    return set(store.get(where=where, include=[])["ids"])  # type: ignore[attr-defined]


def _delete(store: VectorStore, ids: list[str]) -> None:
    for start in range(0, len(ids), _WRITE_BATCH_SIZE):
        batch = ids[start:start + _WRITE_BATCH_SIZE]
        if get_settings().vector_store == "chroma":  # it logs a warning for every id that is already gone
            batch = store.get(ids=batch, include=[])["ids"]  # type: ignore[attr-defined]
        if batch:
            store.delete(ids=batch)


def last_upload_started() -> int:
    """Call this when an upload is requested, and pass the result to `add_documents`."""
    return _upload_table().last_started()


def add_documents(documents: list[Document], tenant_id: str, requested_after: Optional[int] = None) -> Stored:
    """Embed and store chunks for one tenant, replacing older versions of the same documents.

    A document is identified by its tenant and `source`. Searches keep using the previous version
    until all new chunks are stored, then switch to the new one in a single step. If the upload
    fails, they stay on the previous version. When uploads of one document overlap, the one that
    started last wins. An upload doesn't bring back a document that was deleted in the meantime.
    Reading the files can take long, so pass what `last_upload_started` returned before that.

    Servers that share a vector store must share the upload table too. With separate tables, both
    versions show up until the replaced one is deleted, and after uploads that overlap, until the
    next upload of that document.
    """
    tenant_id = _checked_tenant(tenant_id)
    if not documents:
        return Stored(0, {})
    store, table = get_vector_store(), _upload_table()
    if requested_after is None:
        requested_after = table.last_started()

    sources = {doc.metadata.get("source", "unknown") for doc in documents}
    # Each document gets its own upload id, because each is replaced on its own later.
    upload_ids = {_document_id(tenant_id, source): uuid.uuid4().hex for source in sources}
    stamped, ids = [], []
    chunk_counts: Counter[str] = Counter()
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        document = _document_id(tenant_id, source)
        metadata = {**doc.metadata, "source": source, "tenant_id": tenant_id, "upload_id": upload_ids[document]}
        stamped.append(Document(page_content=doc.page_content, metadata=metadata))
        ids.append(_chunk_id(document, upload_ids[document], chunk_counts[document]))
        chunk_counts[document] += 1

    # List older chunks before writing anything. If this came later, two servers with separate tables
    # could each find, and delete, the other's new upload.
    older = {chunk_id for source in sources for chunk_id in _existing_chunk_ids(store, tenant_id, source)}
    older_uploads, random_ids = _group_by_upload(older)

    batch = uuid.uuid4().hex
    table.start(batch, tenant_id, {document: (upload_ids[document], count)
                                   for document, count in chunk_counts.items()})
    try:
        last_write = None
        for start in range(0, len(ids), _WRITE_BATCH_SIZE):
            end = start + _WRITE_BATCH_SIZE
            last_write = _store_chunks(store, stamped[start:end], ids[start:end])
            table.keep_alive(batch)
        if last_write and not pinecone_writes.wait_until_searchable(_get_pinecone_index(), last_write):
            # Switch anyway: failing would only make the client upload the same chunks again.
            logger.warning("Pinecone stored an upload, but it may not be searchable yet. "
                           "Until it is, its documents can be missing from answers.")
        table.switch(batch, untracked=older_uploads, requested_after=requested_after)
    except BaseException:  # also when a script is stopped with Ctrl-C
        _abandon(table, batch)
        raise

    # The new version is live, so a problem from here on must not report the upload as failed.
    try:
        _delete(store, random_ids)  # not part of any upload, so the table can't keep them for a while
        clean_up()
    except Exception:
        logger.exception("Could not delete old chunks; the next upload tries again")
    return Stored(len(ids), {source: upload_ids[_document_id(tenant_id, source)] for source in sources})


def delete_document(source: str, tenant_id: str) -> bool:
    """Delete one document of one tenant. Returns False if there is no such document.

    This is recorded as a new version without any chunks. So searches that start from now on leave
    the document out, and an upload that started earlier can't bring it back. Its text is deleted
    by `clean_up`, when no search can be using it anymore.
    """
    tenant_id = _checked_tenant(tenant_id)
    store, table = get_vector_store(), _upload_table()
    document = _document_id(tenant_id, source)
    older_uploads, random_ids = _group_by_upload(_existing_chunk_ids(store, tenant_id, source))
    known = table.uploads_of([document])
    exists = any(upload.state == PENDING or (upload.state == CURRENT and upload.chunks) for upload in known.values())
    untracked = any(upload_id not in known for _, upload_id, _, _ in older_uploads)
    if not (exists or untracked or random_ids):
        return False

    batch = uuid.uuid4().hex
    table.start(batch, tenant_id, {document: (uuid.uuid4().hex, 0)})
    try:
        table.switch(batch, untracked=older_uploads)
    except BaseException:
        _abandon(table, batch)
        raise
    _delete(store, random_ids)  # the table can't keep track of these, so a failure must reach the caller
    return True


def _store_chunks(store: VectorStore, chunks: list[Document], ids: list[str]) -> Optional[pinecone_writes.Write]:
    """Store chunks. Returns the write to wait for, if searches may not include it right away."""
    if get_settings().vector_store == "pinecone":
        return pinecone_writes.write(_get_pinecone_index(), get_embeddings(), chunks, ids)
    store.add_documents(chunks, ids=ids)
    return None


def _abandon(table: UploadTable, batch: str) -> None:
    try:
        table.abandon(batch)
    except Exception:  # keep the original error; an upload without progress is given up later
        logger.exception("Could not mark a failed upload")


def clean_up() -> None:
    """Delete the chunks of replaced and failed uploads once no search can be using them."""
    table = _upload_table()
    for upload in table.expired():
        try:
            _delete(get_vector_store(), [_chunk_id(upload.document, upload.upload_id, number)
                                         for number in range(upload.first_chunk, upload.first_chunk + upload.chunks)])
            table.chunks_deleted(upload)
        except Exception:  # one upload that can't be deleted must not keep the others stored
            logger.exception("Could not delete the chunks of an old upload; trying again later")


def wait_and_clean_up() -> None:
    """Wait until replaced uploads can be deleted, then delete them. For scripts that end after an upload."""
    if _upload_table().has_replaced():
        time.sleep(uploads.GRACE_SECONDS + 1)
        clean_up()


def check_upload_table() -> None:
    """Fail with a clear message if the upload table can't be used."""
    try:
        _upload_table()
    except Exception as exc:
        raise RuntimeError(f"Can't open the upload table at {_upload_table_path()}. Set UPLOAD_TABLE_PATH to a "
                           "file in a folder this app can write to.") from exc


def similarity_search(query: str, k: int, tenant_id: str) -> list[Document]:
    """Search within exactly one tenant. A missing tenant is an error, never a wider search.

    Documents are returned in the version that was current when the search started. Chunks of
    uploads that started later are dropped, and since they took the place of others, the search
    runs again. It also runs again if it was so slow that older chunks may have been deleted.
    """
    tenant_id = _checked_tenant(tenant_id)
    store, table = get_vector_store(), _upload_table()
    leave_out: set[str] = set()  # uploads that were found although they must not be shown
    replaced: dict[str, str] = {}  # current upload of documents that still have chunks from before v1.2
    results: Optional[list[Document]] = None
    for attempt in range(_SEARCH_ATTEMPTS):
        began = time.time()  # the clock that also decides when old chunks are deleted
        last_started = table.last_started()  # before reading `hidden`, so no upload is in neither
        hidden = table.hidden(tenant_id, first=leave_out)
        wanted = max(k, min(k * _MORE_PER_ATTEMPT ** attempt, _MAX_RESULTS))
        found = store.similarity_search(query, k=wanted, filter=_search_filter(tenant_id, hidden, replaced))
        if time.time() - began > _MAX_TRY_SECONDS:
            results = None
            continue
        known = table.uploads_of(
            _document_id(tenant_id, source) for source in {doc.metadata["source"] for doc in found} | set(replaced))
        current = {upload.document: upload.upload_id for upload in known.values() if upload.state == CURRENT}
        still_replaced = {source: current.get(_document_id(tenant_id, source), "") for source in replaced}
        results = []
        for doc in found:
            source, upload_id = doc.metadata["source"], doc.metadata.get("upload_id")
            current_id = current.get(_document_id(tenant_id, source))
            upload = known.get(upload_id or "")
            if upload_id is None and current_id:
                still_replaced[source] = current_id
            elif upload is None:  # from a server with its own table, or the table was lost
                results.append(doc)
            elif (upload.id > last_started or upload.state == DELETED
                  or (len(hidden) == MAX_HIDDEN and upload.state != CURRENT)):
                leave_out.add(upload.upload_id)
            else:  # was current when the search started; its chunks are kept for a while if it no longer is
                results.append(doc)
        if len(results) == len(found) and still_replaced == replaced:
            break
        replaced = still_replaced
    if results is None:
        raise SearchTooSlowError(f"The vector store took more than {_MAX_TRY_SECONDS:.0f} seconds to search")
    return results[:k]


def _search_filter(tenant_id: str, hidden: list[str], replaced: dict[str, str]) -> dict:
    """Match one tenant, without hidden uploads and without old chunks of `replaced` documents."""
    tenant = {"tenant_id": tenant_id}
    conditions: list[dict] = []
    if hidden:
        not_hidden: dict = {"upload_id": {"$nin": hidden}}
        if get_settings().vector_store == "pinecone":
            # Chroma's $nin also matches chunks without an upload id. Pinecone doesn't promise that.
            not_hidden = {"$or": [not_hidden, {"upload_id": {"$exists": False}}]}
        conditions.append(not_hidden)
    if replaced:
        conditions.append({"$or": [{"source": {"$nin": sorted(replaced)}},
                                   {"upload_id": {"$in": sorted(replaced.values())}}]})
    return {"$and": [tenant, *conditions]} if conditions else tenant
