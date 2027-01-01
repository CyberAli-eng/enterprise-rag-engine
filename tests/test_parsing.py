"""Text extraction from uploaded files."""
import io
import json
import subprocess
import sys
import time
import zipfile

import docx
import pytest
from pypdf import PdfReader, PdfWriter

from app.services import extract, parsing
from app.services.extract import ExtractionError
from app.services.parsing import UnreadableDocumentError, parse_document


def make_pdf(*pages: str) -> bytes:
    """A minimal text PDF, one string per page."""
    count = len(pages)
    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Count {count} /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(count))}] >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else ""
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R "
                       "/Resources << /Font << /F1 3 0 R >> >> >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    return out + f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()


def make_docx() -> bytes:
    document = docx.Document()
    document.add_paragraph("Leave policy")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Annual leave"
    table.rows[0].cells[1].text = "24 days"
    document.add_paragraph("Ask HR for details")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _encrypted(password: str) -> bytes:
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(make_pdf("Secret plan"))))
    writer.encrypt(user_password=password, owner_password="owner", algorithm="RC4-128")
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("name", ["notes.txt", "NOTES.MD"])
def test_plain_text(name):
    (doc,) = parse_document(name, "Größe: 24 days".encode())
    assert doc.page_content == "Größe: 24 days"
    assert doc.metadata == {"source": name}


def test_pdf_keeps_page_numbers_and_skips_empty_pages():
    docs = parse_document("policy.pdf", make_pdf("Annual leave is 24 days", "", "Remote work is allowed"))
    assert [(d.metadata["page"], d.page_content.strip()) for d in docs] == [
        (1, "Annual leave is 24 days"), (3, "Remote work is allowed")]
    assert {d.metadata["source"] for d in docs} == {"policy.pdf"}


def test_docx_keeps_tables_in_document_order():
    (doc,) = parse_document("policy.docx", make_docx())
    assert doc.page_content == "Leave policy\nAnnual leave | 24 days\nAsk HR for details"


def test_pdf_that_only_restricts_editing_can_be_read():
    (doc,) = parse_document("a.pdf", _encrypted(password=""))
    assert "Secret plan" in doc.page_content


@pytest.mark.parametrize("name, raw, message", [
    ("a.exe", b"MZ", "Unsupported file type"),
    ("noextension", b"hello", "Unsupported file type"),
    ("a.txt", b"\xff\xfe\x00", "not valid UTF-8"),
    ("a.txt", b"  \n ", "no readable text"),
    ("a.pdf", b"not a pdf", "could not be read"),
    ("a.docx", b"not a docx", "could not be read"),
])
def test_bad_files_are_rejected_with_a_clear_message(name, raw, message):
    with pytest.raises(UnreadableDocumentError, match=message):
        parse_document(name, raw)


def test_scanned_pdf_without_text_is_rejected():
    with pytest.raises(UnreadableDocumentError, match="no readable text"):
        parse_document("scan.pdf", make_pdf("", ""))


def test_password_protected_pdf_is_rejected():
    with pytest.raises(UnreadableDocumentError, match="password-protected"):
        parse_document("a.pdf", _encrypted(password="hunter2"))


def test_pdf_with_too_many_pages_is_rejected(monkeypatch):
    monkeypatch.setattr(extract, "MAX_PDF_PAGES", 2)
    with pytest.raises(ExtractionError, match="more than 2 pages"):
        extract.extract_pdf(make_pdf("1", "2", "3"))


def test_docx_that_unpacks_to_a_huge_size_is_rejected():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"0" * (extract.MAX_UNPACKED_BYTES + 1))
    assert len(buffer.getvalue()) < 1024 * 1024  # small enough to pass the upload limit
    with pytest.raises(UnreadableDocumentError, match="too large"):
        parse_document("bomb.docx", buffer.getvalue())


def test_too_much_extracted_text_is_rejected(monkeypatch):
    monkeypatch.setattr(parsing, "MAX_TEXT_CHARS", 10)
    with pytest.raises(UnreadableDocumentError, match="too much text"):
        parse_document("a.txt", b"more than ten characters")
    monkeypatch.setattr(extract, "MAX_TEXT_CHARS", 10)
    with pytest.raises(ExtractionError, match="too much text"):
        extract.extract_pdf(make_pdf("first page", "second page"))


def _docx_with_table(rows, cols, change=lambda table: None) -> bytes:
    document = docx.Document()
    change(document.add_table(rows=rows, cols=cols))
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_cell_claiming_a_huge_width_is_read_once():
    def widen(table):
        table.cell(0, 0).text = "wide"
        table.cell(0, 0)._tc.grid_span = 20_000_000

    started = time.monotonic()
    (doc,) = parse_document("wide.docx", _docx_with_table(1, 1, widen))
    assert doc.page_content == "wide"
    assert time.monotonic() - started < 10  # took minutes when merged cells were expanded


def test_long_vertically_merged_column_is_read_once():
    def merge(table):
        for row in table._tbl.tr_lst:
            row.tc_lst[0].vMerge = "continue"
        table._tbl.tr_lst[0].tc_lst[0].vMerge = "restart"
        table._tbl.tr_lst[0].tc_lst[0].p_lst[0].add_r().text = "merged"

    (doc,) = parse_document("tall.docx", _docx_with_table(1500, 1, merge))
    assert doc.page_content.strip() == "merged"


def test_text_in_nested_tables_is_kept():
    def nest(table):
        table.cell(0, 0).text = "outer"
        table.cell(0, 0).add_table(rows=1, cols=1).cell(0, 0).text = "inner"

    (doc,) = parse_document("nested.docx", _docx_with_table(1, 1, nest))
    assert doc.page_content.split() == ["outer", "inner"]


def test_file_that_takes_too_long_is_stopped(monkeypatch):
    monkeypatch.setattr(parsing, "PARSE_TIMEOUT_SECONDS", 0.01)
    with pytest.raises(UnreadableDocumentError, match="took too long"):
        parse_document("slow.pdf", make_pdf("text"))


def test_broken_characters_in_a_pdf_are_replaced(monkeypatch):
    output = b'{"pages": [[1, "24 days \\ud800"]]}'
    monkeypatch.setattr(parsing.subprocess, "run",
                        lambda *a, **k: parsing.subprocess.CompletedProcess(a, 0, output, b""))
    (doc,) = parse_document("a.pdf", b"")
    assert doc.page_content == "24 days ?"


@pytest.mark.skipif(sys.platform != "linux", reason="the memory limit only applies on Linux")
def test_file_that_needs_too_much_memory_is_stopped():
    # Stands in for a hostile file: an extractor that asks for twice the allowed memory.
    script = ("from app.services import extract\n"
              "extract.EXTRACTORS['.pdf'] = lambda raw: bytearray(2 * extract.MAX_MEMORY_BYTES)\n"
              "extract.main()")
    done = subprocess.run([sys.executable, "-c", script, ".pdf"], input=b"", capture_output=True, check=True)
    assert json.loads(done.stdout) == {"error": "needs too much memory to read"}
