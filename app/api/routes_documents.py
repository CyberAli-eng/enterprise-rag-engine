import logging

from fastapi import APIRouter, Depends, HTTPException

from app.core.security import authorize_tenant, enforce_rate_limit, verify_api_key
from app.models.schemas import DeleteRequest, DeleteResponse
from app.services.vector_store import delete_document

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"], dependencies=[Depends(enforce_rate_limit)])


# Not DELETE with the name in the URL: servers log URLs, and document names can be confidential.
@router.post("/delete", response_model=DeleteResponse)
def delete(request: DeleteRequest, api_key: str = Depends(verify_api_key)) -> DeleteResponse:
    tenant_id = authorize_tenant(api_key, request.tenant_id)
    try:
        found = delete_document(request.source, tenant_id=tenant_id)
    except Exception:
        logger.exception("Failed to delete document")
        raise HTTPException(status_code=502, detail="Could not delete the document completely. Please try again")
    if not found:
        raise HTTPException(status_code=404, detail="No document with this name")
    logger.info("Deleted a document for tenant=%s", tenant_id)
    return DeleteResponse(source=request.source, tenant_id=tenant_id)
