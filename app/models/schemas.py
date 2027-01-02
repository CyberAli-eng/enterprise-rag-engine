from typing import Optional

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    tenant_id: Optional[str] = Field(default=None, description="Tenant whose documents are searched. Required unless the API key is bound to exactly one tenant.")


class SourceChunk(BaseModel):
    source: str
    snippet: str
    page: Optional[int] = Field(default=None, description="Page number, for PDF sources")
    upload_id: Optional[str] = Field(default=None, description="The upload this text came from, as returned by /ingest. Missing for documents stored before v1.1.")


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


class IngestedFile(BaseModel):
    source: str
    upload_id: str = Field(..., description="Changes with every upload, and is returned with each answer that uses it.")
    pages_without_text: list[int] = Field(..., description="PDF pages that can't be searched, for example because they are scans.")


class IngestResponse(BaseModel):
    documents_ingested: int
    chunks_created: int
    tenant_id: str
    files: list[IngestedFile]


class DeleteRequest(BaseModel):
    source: str = Field(..., min_length=1, description="Name of the document, exactly as it was uploaded.")
    tenant_id: Optional[str] = Field(default=None, description="Tenant that owns the document. Required unless the API key is bound to exactly one tenant.")


class DeleteResponse(BaseModel):
    source: str
    tenant_id: str


class HealthResponse(BaseModel):
    status: str
    environment: str
    vector_store: str
    llm_provider: str
