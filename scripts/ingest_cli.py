#!/usr/bin/env python
"""
Bulk-ingest every .txt, .md, .pdf and .docx file in a folder into the configured vector store,
without going through the HTTP API. Running it again replaces documents that
changed (matched by their path inside the folder). Useful for seeding a demo or for
scheduled batch ingestion jobs.

Usage:
    python scripts/ingest_cli.py ./sample_docs/acme --tenant-id acme
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.services.chunking import chunk_documents  # noqa: E402
from app.services.parsing import SUPPORTED_EXTENSIONS, UnreadableDocumentError, parse_file  # noqa: E402
from app.services.vector_store import add_documents, last_upload_started, wait_and_clean_up  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk ingest documents into the RAG vector store")
    parser.add_argument("folder", type=str, help="Folder containing .txt, .md, .pdf or .docx files")
    parser.add_argument("--tenant-id", type=str, required=True, help="Tenant that owns these documents")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        raise SystemExit(f"Not a directory: {folder}")

    requested_after = last_upload_started()  # documents deleted from now on stay deleted
    documents, file_count = [], 0
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        name = path.relative_to(folder).as_posix()
        try:
            parsed = parse_file(name, path.read_bytes())
        except UnreadableDocumentError as exc:
            print(f"Skipped: {exc}", file=sys.stderr)
            continue
        documents.extend(parsed.documents)
        if parsed.pages_without_text:
            pages = ", ".join(map(str, parsed.pages_without_text))
            print(f"{name}: no text on page {pages}. Scanned pages need OCR first.", file=sys.stderr)
        file_count += 1

    if not documents:
        print("No readable .txt, .md, .pdf or .docx files found.")
        return

    chunks = chunk_documents(documents)
    try:
        count = add_documents(chunks, tenant_id=args.tenant_id, requested_after=requested_after).chunks
        print(f"Ingested {file_count} files -> {count} chunks (tenant={args.tenant_id})")
    finally:
        if get_settings().vector_store == "pinecone":
            # A server elsewhere has its own upload table, so it would keep showing what this replaced.
            print("Deleting replaced versions. This can take a minute.", flush=True)
            wait_and_clean_up()


if __name__ == "__main__":
    main()
