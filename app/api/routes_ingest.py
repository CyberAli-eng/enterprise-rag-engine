import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.core.security import authorize_tenant, enforce_rate_limit, verify_api_key
from app.models.schemas import IngestedFile, IngestResponse
from app.services.chunking import chunk_documents
from app.services.parsing import UnreadableDocumentError, parse_file
from app.services.vector_store import add_documents, last_upload_started
from langchain_core.documents import Document

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ingest", tags=["ingest"], dependencies=[Depends(enforce_rate_limit)])

_MAX_FILES = 20
_MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB per file — guards against abuse/oversized uploads


# Ingestion gets its own few threads, so slow uploads can't use up the ones that answer queries.
_ingest_threads = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ingest")


def _parse_and_store(uploads: list[tuple[str, bytes]], tenant_id: str,
                     requested_after: int) -> tuple[int, list[IngestedFile]]:
    parsed = [(name, parse_file(name, raw)) for name, raw in uploads]
    documents: list[Document] = [document for _, file in parsed for document in file.documents]
    stored = add_documents(chunk_documents(documents), tenant_id=tenant_id, requested_after=requested_after)
    return stored.chunks, [IngestedFile(source=name, upload_id=stored.upload_ids[name],
                                        pages_without_text=file.pages_without_text) for name, file in parsed]


@router.post("", response_model=IngestResponse)
async def ingest_documents(
    files: list[UploadFile] = File(...),
    tenant_id: Optional[str] = Form(default=None),
    api_key: str = Depends(verify_api_key),
) -> IngestResponse:
    tenant_id = authorize_tenant(api_key, tenant_id)  # 400/403 before reading any file
    if len(files) > _MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Too many files: send at most {_MAX_FILES} per request")

    uploads = []
    for f in files:
        name = f.filename or "upload"
        raw = await f.read(_MAX_FILE_BYTES + 1)
        if len(raw) > _MAX_FILE_BYTES:
            raise HTTPException(status_code=400, detail=f"{name} exceeds 5MB limit")
        uploads.append((name, raw))

    loop = asyncio.get_running_loop()
    try:
        # Before waiting for a thread and reading the files: a delete that comes after this must win.
        requested_after = await asyncio.to_thread(last_upload_started)
        count, ingested = await loop.run_in_executor(
            _ingest_threads, _parse_and_store, uploads, tenant_id, requested_after)
    except UnreadableDocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logger.exception("Failed to ingest document")
        raise HTTPException(status_code=502, detail="Upstream embedding/vector store request failed")

    logger.info("Ingested %d files (%d chunks) for tenant=%s", len(files), count, tenant_id)
    return IngestResponse(documents_ingested=len(files), chunks_created=count, tenant_id=tenant_id, files=ingested)
