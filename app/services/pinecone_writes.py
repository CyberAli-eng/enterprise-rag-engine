"""
Writes to Pinecone, and waits until searches can find what was written.

Pinecone confirms a write before searches include it. Serverless indexes number their writes, and
every search reports the newest write it includes, so a search can show whether it has caught up:
https://docs.pinecone.io/guides/index-data/check-data-freshness
"""
import logging
import multiprocessing
import time
from typing import Any, NamedTuple, Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

# An upload normally shows up within seconds.
MAX_WAIT_SECONDS = 30.0
_FIRST_PAUSE_SECONDS = 0.1
_LONGEST_PAUSE_SECONDS = 2.0
_QUERY_TIMEOUT_SECONDS = 10.0
_UPSERT_TIMEOUT_SECONDS = 60.0
# Requests are limited to 2 MB. With the largest OpenAI embeddings, a record takes about 75 KB as JSON.
_RECORDS_PER_REQUEST = 16
# All uploads share these. With the SDK's default of one, a slow request would hold up every upload.
POOL_THREADS = 8
# Give up early if Pinecone answers, but without the number this needs.
_MAX_ANSWERS_WITHOUT_NUMBER = 3


class Write(NamedTuple):
    number: int  # the log sequence number (LSN) of the last request
    vector: list[float]  # any stored vector, to search with


def write(index: Any, embeddings: Embeddings, documents: list[Document], ids: list[str]) -> Optional[Write]:
    """Store chunks the way LangChain does, which doesn't return the number of the write.

    Returns None if the index doesn't number its writes.
    """
    vectors = embeddings.embed_documents([doc.page_content for doc in documents])
    records = [(chunk_id, vector, {**doc.metadata, "text": doc.page_content})
               for chunk_id, vector, doc in zip(ids, vectors, documents)]
    requests = [index.upsert(vectors=records[start:start + _RECORDS_PER_REQUEST],
                             async_req=True, _return_http_data_only=False, _request_timeout=_UPSERT_TIMEOUT_SECONDS)
                for start in range(0, len(records), _RECORDS_PER_REQUEST)]
    numbers = [_number(request.get(), "x-pinecone-request-lsn") for request in requests]
    if not vectors or any(number is None for number in numbers):
        return None
    return Write(max(number for number in numbers if number is not None), vectors[-1])


def wait_until_searchable(index: Any, last: Write) -> bool:
    """Wait until a search includes this write and all earlier ones. Returns whether that is certain.

    The chunks are already stored, so problems here are logged and never raised.
    """
    give_up_at = time.monotonic() + MAX_WAIT_SECONDS
    pause, answers_without_number = _FIRST_PAUSE_SECONDS, 0
    while (remaining := give_up_at - time.monotonic()) > 0:
        try:
            # async_req, because the SDK can't return the headers of a plain query. The SDK repeats
            # failed requests itself, so only the timeout of get() is a real limit.
            request = index.query(vector=last.vector, top_k=1, async_req=True, _return_http_data_only=False,
                                  _request_timeout=min(_QUERY_TIMEOUT_SECONDS, remaining))
            included = _number(request.get(timeout=remaining), "x-pinecone-max-indexed-lsn")
        except multiprocessing.TimeoutError:
            return False
        except Exception as exc:
            status = getattr(exc, "status", None)
            logger.warning("Could not check whether an upload is searchable: %s, status %s", type(exc).__name__, status)
            if isinstance(status, int) and 400 <= status < 500 and status != 429:
                return False  # asking again won't help
        else:
            if included is None:
                answers_without_number += 1
                if answers_without_number == _MAX_ANSWERS_WITHOUT_NUMBER:
                    return False
            elif included >= last.number:
                return True
        time.sleep(max(0.0, min(pause, give_up_at - time.monotonic())))
        pause = min(pause * 2, _LONGEST_PAUSE_SECONDS)
    return False


def _number(response: tuple[Any, int, Any], header: str) -> Optional[int]:
    _, _, headers = response
    value = headers.get(header)
    return int(value) if value is not None and value.isdecimal() else None
