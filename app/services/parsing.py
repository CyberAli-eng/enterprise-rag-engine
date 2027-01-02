"""
Turns an uploaded file into documents ready for chunking.

Uploads are untrusted. PDF and DOCX files are read in a separate process with a time limit
(see extract.py), which also caps page count, unpacked size, text length and, on Linux, memory. Anything that
can't be read raises UnreadableDocumentError with a message that is safe to show to the caller.
"""
import json
import logging
import subprocess
import sys
from pathlib import Path, PurePath
from typing import NamedTuple

from langchain_core.documents import Document

from app.services.extract import EXTRACTORS, MAX_TEXT_CHARS, Page

logger = logging.getLogger(__name__)

PARSE_TIMEOUT_SECONDS = 30.0
_TEXT_EXTENSIONS = {".txt", ".md"}
SUPPORTED_EXTENSIONS = frozenset(_TEXT_EXTENSIONS | EXTRACTORS.keys())
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class UnreadableDocumentError(ValueError):
    """The file is unsupported, damaged, protected, empty or too large."""


class ParsedFile(NamedTuple):
    documents: list[Document]
    pages_without_text: list[int]  # usually scans, which need OCR before they can be searched


def parse_document(filename: str, raw: bytes) -> list[Document]:
    """Extract text from one file. PDFs give one document per page, with its page number."""
    return parse_file(filename, raw).documents


def parse_file(filename: str, raw: bytes) -> ParsedFile:
    """Like parse_document, but also says which pages had no text."""
    extension = PurePath(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnreadableDocumentError(f"Unsupported file type: {filename} (supported: {supported})")

    if extension in _TEXT_EXTENSIONS:
        pages: list[Page] = [(None, _decode(filename, raw))]
    else:
        pages = _extract_in_subprocess(filename, extension, raw)

    documents = []
    for number, text in pages:
        if text.strip():
            metadata = {"source": filename} if number is None else {"source": filename, "page": number}
            documents.append(Document(page_content=text, metadata=metadata))
    if not documents:
        raise UnreadableDocumentError(f"{filename} contains no readable text (scanned documents need OCR first)")
    return ParsedFile(documents, [number for number, text in pages if number is not None and not text.strip()])


def _decode(filename: str, raw: bytes) -> str:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnreadableDocumentError(f"{filename} is not valid UTF-8 text") from exc
    if len(text) > MAX_TEXT_CHARS:
        raise UnreadableDocumentError(f"{filename} contains too much text")
    return text


def _extract_in_subprocess(filename: str, extension: str, raw: bytes) -> list[Page]:
    command = [sys.executable, "-m", "app.services.extract", extension]
    try:
        done = subprocess.run(command, input=raw, capture_output=True, cwd=_PROJECT_ROOT,
                              timeout=PARSE_TIMEOUT_SECONDS, check=False)
    except subprocess.TimeoutExpired as exc:
        logger.warning("Stopped parsing %s after %s seconds", filename, PARSE_TIMEOUT_SECONDS)
        raise UnreadableDocumentError(f"{filename} took too long to read") from exc

    if done.returncode != 0:  # the libraries raise many error types on damaged files
        reason = done.stderr.decode(errors="replace").strip().splitlines()[-1:]
        logger.warning("Could not parse %s: %s", filename, reason)
        raise UnreadableDocumentError(f"{filename} could not be read. The file may be damaged or need too much memory")

    result = json.loads(done.stdout)
    if "error" in result:
        raise UnreadableDocumentError(f"{filename} {result['error']}")
    # PDFs can map glyphs to half of a surrogate pair, which can't be stored as UTF-8.
    return [(number, text.encode("utf-8", "replace").decode("utf-8")) for number, text in result["pages"]]
