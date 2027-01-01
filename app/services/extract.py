"""
Extracts text from one PDF or DOCX file, given on stdin, and prints it as JSON.

parsing.py runs this as a separate process: a small crafted file can keep the PDF and DOCX
libraries busy for minutes, and a process, unlike a thread, can be stopped. It imports nothing
from the rest of the app so that it starts quickly.
"""
import io
import json
import sys
import zipfile
from collections.abc import Iterator

MAX_PDF_PAGES = 500
MAX_TEXT_CHARS = 5_000_000
MAX_UNPACKED_BYTES = 50 * 1024 * 1024
# Long everyday files (500 pages) need about 100 MB, so this leaves plenty of room.
MAX_MEMORY_BYTES = 512 * 1024 * 1024
_MAX_TABLE_DEPTH = 5

Page = tuple[int | None, str]


class ExtractionError(Exception):
    """A problem worth explaining to the person who uploaded the file."""


def _limited(texts: Iterator[str]) -> Iterator[str]:
    length = 0
    for text in texts:
        length += len(text)
        if length > MAX_TEXT_CHARS:
            raise ExtractionError("contains too much text")
        yield text


def extract_pdf(raw: bytes) -> list[Page]:
    from pypdf import PasswordType, PdfReader

    reader = PdfReader(io.BytesIO(raw))
    # PDFs that only restrict printing or editing open with an empty password.
    if reader.is_encrypted and reader.decrypt("") == PasswordType.NOT_DECRYPTED:
        raise ExtractionError("is password-protected")
    if len(reader.pages) > MAX_PDF_PAGES:
        raise ExtractionError(f"has more than {MAX_PDF_PAGES} pages")
    return list(enumerate(_limited(page.extract_text() for page in reader.pages), start=1))


def extract_docx(raw: bytes) -> list[Page]:
    import docx

    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_UNPACKED_BYTES:
            raise ExtractionError("is too large when unpacked")
    return [(None, "\n".join(_limited(_docx_lines(docx.Document(io.BytesIO(raw))))))]


def _docx_lines(container, depth: int = 0) -> Iterator[str]:
    """Paragraphs and table rows in document order. `container` is a document or a table cell."""
    from docx.table import Table, _Cell

    for block in container.iter_inner_content():
        if not isinstance(block, Table):
            yield block.text
            continue
        if depth >= _MAX_TABLE_DEPTH:
            raise ExtractionError("has tables nested too deeply")
        for row in block._tbl.tr_lst:
            # Read each stored cell once. `row.cells` repeats merged cells, which a crafted
            # file can turn into millions of copies.
            cells = (_Cell(tc, block) for tc in row.tc_lst if tc.vMerge != "continue")
            yield " | ".join(" ".join(_docx_lines(cell, depth + 1)) for cell in cells)


EXTRACTORS = {".pdf": extract_pdf, ".docx": extract_docx}


def _limit_memory() -> None:
    """Make allocations beyond the limit fail. Only Linux enforces this reliably."""
    if sys.platform != "linux":
        return
    import resource

    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = MAX_MEMORY_BYTES if hard == resource.RLIM_INFINITY else min(MAX_MEMORY_BYTES, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def main() -> None:
    _limit_memory()
    try:
        result: dict[str, object] = {"pages": EXTRACTORS[sys.argv[1]](sys.stdin.buffer.read())}
    except ExtractionError as exc:
        result = {"error": str(exc)}
    except MemoryError:
        result = {"error": "needs too much memory to read"}
    json.dump(result, sys.stdout)


if __name__ == "__main__":
    main()
