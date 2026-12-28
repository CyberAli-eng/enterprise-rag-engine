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
from collections import defaultdict
from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from app.config import get_settings
from app.services.embeddings import get_embeddings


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

    return PineconeVectorStore(index=_get_pinecone_index(), embedding=embeddings)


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
            dimension=384 if settings.embedding_provider == "local" else 1536,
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


def _chunk_id(tenant_id: str, source: str, position: int) -> str:
    return f"{_chunk_id_prefix(tenant_id, source)}{position}"


def _existing_chunk_ids(store: VectorStore, tenant_id: str, source: str) -> set[str]:
    """Ids of the chunks currently stored for one document of one tenant."""
    if get_settings().vector_store == "pinecone":
        # Serverless indexes can list ids by prefix but can't filter deletes by metadata.
        pages = _get_pinecone_index().list(prefix=_chunk_id_prefix(tenant_id, source))
        return {chunk_id for page in pages for chunk_id in page}
    where = {"$and": [{"tenant_id": tenant_id}, {"source": source}]}
    return set(store.get(where=where, include=[])["ids"])


def add_documents(documents: list[Document], tenant_id: str) -> int:
    """Embed and store chunks for one tenant, replacing older versions of the same documents.

    A document is identified by its tenant and `source`. The new chunks are written before
    the outdated ones are deleted, so a failed upload keeps the previous version searchable.
    """
    tenant_id = _checked_tenant(tenant_id)
    if not documents:
        return 0
    store = get_vector_store()

    positions: dict[str, int] = defaultdict(int)
    stamped, ids = [], []
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        stamped.append(Document(page_content=doc.page_content,
                                metadata={**doc.metadata, "source": source, "tenant_id": tenant_id}))
        ids.append(_chunk_id(tenant_id, source, positions[source]))
        positions[source] += 1

    previous = set().union(*(_existing_chunk_ids(store, tenant_id, source) for source in positions))
    store.add_documents(stamped, ids=ids)
    outdated = sorted(previous - set(ids))
    if outdated:
        store.delete(ids=outdated)
    return len(ids)


def similarity_search(query: str, k: int, tenant_id: str) -> list[Document]:
    """Search within exactly one tenant. A missing tenant is an error, never a wider search."""
    filter_ = {"tenant_id": _checked_tenant(tenant_id)}
    return get_vector_store().similarity_search(query, k=k, filter=filter_)
