import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import routes_documents, routes_health, routes_ingest, routes_query
from app.config import get_settings
from app.core.logging_config import configure_logging
from app.services.vector_store import check_upload_table, clean_up

configure_logging()
logger = logging.getLogger(__name__)

settings = get_settings()

_CLEAN_UP_EVERY_SECONDS = 60.0


async def _clean_up_regularly() -> None:
    while True:
        await asyncio.sleep(_CLEAN_UP_EVERY_SECONDS)
        try:
            await asyncio.to_thread(clean_up)
        except Exception:
            logger.exception("Could not delete old chunks; trying again later")


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await asyncio.to_thread(check_upload_table)  # better to fail now than on every request
    # Without this, replaced text would stay stored until somebody uploads something again.
    task = asyncio.create_task(_clean_up_regularly())
    yield
    task.cancel()


app = FastAPI(
    title=settings.app_name,
    description="Secure Retrieval-Augmented Generation engine for connecting "
    "unstructured corporate data to LLMs.",
    version="1.2.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origin_list,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=["Retry-After"],  # browsers hide it from other origins otherwise
)

app.include_router(routes_health.router)
app.include_router(routes_ingest.router)
app.include_router(routes_query.router)
app.include_router(routes_documents.router)

if not settings.api_key_list and settings.environment == "production":
    logger.warning(
        "No API_KEYS configured while ENVIRONMENT=production — the API is running unauthenticated!"
    )


@app.get("/")
def root():
    return {"service": settings.app_name, "status": "live", "docs": "/docs"}
