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
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from app.config import get_settings
from app.services.embeddings import get_embeddings


logger = logging.getLogger(__name__)

# Below every backend's limit (Chroma's depends on the SQLite build and can be as low as 166).
_WRITE_BATCH_SIZE = 100

# Uploads of the same document must not overlap. A fixed set of locks shared by hash keeps
# memory bounded; unrelated documents only occasionally wait for each other.
_document_locks = [threading.Lock() for _ in range(64)]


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

    return Chroma(
        collection_name=get_settings().chroma_collection,
        embedding_function=embeddings,
        persist_directory=get_settings().chroma_persist_dir,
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

    return pc.Index(settings.pinecone_index)


def _checked_tenant(tenant_id: str) -> str:
    if not tenant_id or not tenant_id.strip():
        raise MissingTenantError("tenant_id is required to store or search documents")
    return tenant_id


def _chunk_id_prefix(tenant_id: str, source: str) -> str:
    # JSON keeps the pair unambiguous: ("a", "b/c") and ("a/b", "c") must not collide.
    return hashlib.sha256(json.dumps([tenant_id, source]).encode()).hexdigest()[:32] + "#"


def _existing_chunk_ids(store: VectorStore, tenant_id: str, source: str) -> set[str]:
    """Ids of the chunks currently stored for one document of one tenant."""
    if get_settings().vector_store == "pinecone":
        # Serverless indexes can list ids by prefix but can't filter deletes by metadata.
        pages = _get_pinecone_index().list(prefix=_chunk_id_prefix(tenant_id, source))
        return {chunk_id for page in pages for chunk_id in page}
    where = {"$and": [{"tenant_id": tenant_id}, {"source": source}]}
    return set(store.get(where=where, include=[])["ids"])  # type: ignore[attr-defined]


@contextmanager
def _locked(prefixes: list[str]) -> Iterator[None]:
    """Hold the locks for some documents, always in the same order so uploads can't deadlock."""
    held = [_document_locks[i] for i in sorted({int(p[:8], 16) % len(_document_locks) for p in prefixes})]
    for lock in held:
        lock.acquire()
    try:
        yield
    finally:
        for lock in held:
            lock.release()


def _delete(store: VectorStore, ids: list[str]) -> None:
    for start in range(0, len(ids), _WRITE_BATCH_SIZE):
        store.delete(ids=ids[start:start + _WRITE_BATCH_SIZE])


def add_documents(documents: list[Document], tenant_id: str) -> int:
    """Embed and store chunks for one tenant, replacing older versions of the same documents.

    A document is identified by its tenant and `source`. Every upload gets new chunk ids, and
    the old chunks are deleted only once all new ones are stored, so a failed upload leaves the
    previous version as it was. Uploads of the same document wait for each other within one
    process; two processes uploading it at the same moment can leave both versions stored until
    the next upload.
    """
    tenant_id = _checked_tenant(tenant_id)
    if not documents:
        return 0
    store = get_vector_store()

    upload_id = uuid.uuid4().hex
    stamped, ids, sources = [], [], set()
    for position, doc in enumerate(documents):
        source = doc.metadata.get("source", "unknown")
        sources.add(source)
        stamped.append(Document(page_content=doc.page_content,
                                metadata={**doc.metadata, "source": source, "tenant_id": tenant_id}))
        ids.append(f"{_chunk_id_prefix(tenant_id, source)}{upload_id}-{position}")

    with _locked([_chunk_id_prefix(tenant_id, source) for source in sources]):
        previous: set[str] = set().union(*(_existing_chunk_ids(store, tenant_id, source) for source in sources))
        try:
            for start in range(0, len(ids), _WRITE_BATCH_SIZE):
                end = start + _WRITE_BATCH_SIZE
                store.add_documents(stamped[start:end], ids=ids[start:end])
        except Exception:
            _discard_failed_upload(store, ids)
            raise
        _delete(store, sorted(previous))
    return len(ids)


def _discard_failed_upload(store: VectorStore, ids: list[str]) -> None:
    try:
        _delete(store, ids)
    except Exception:  # keep the original error; the next upload of this document cleans up
        logger.exception("Could not remove the chunks of a failed upload")


def similarity_search(query: str, k: int, tenant_id: str) -> list[Document]:
    """Search within exactly one tenant. A missing tenant is an error, never a wider search."""
    filter_ = {"tenant_id": _checked_tenant(tenant_id)}
    return get_vector_store().similarity_search(query, k=k, filter=filter_)
