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

from app.services.chunking import chunk_documents  # noqa: E402
from app.services.parsing import SUPPORTED_EXTENSIONS, UnreadableDocumentError, parse_document  # noqa: E402
from app.services.vector_store import add_documents  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk ingest documents into the RAG vector store")
    parser.add_argument("folder", type=str, help="Folder containing .txt, .md, .pdf or .docx files")
    parser.add_argument("--tenant-id", type=str, required=True, help="Tenant that owns these documents")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        raise SystemExit(f"Not a directory: {folder}")

    documents, file_count = [], 0
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            documents.extend(parse_document(path.relative_to(folder).as_posix(), path.read_bytes()))
        except UnreadableDocumentError as exc:
            print(f"Skipped: {exc}", file=sys.stderr)
            continue
        file_count += 1

    if not documents:
        print("No readable .txt, .md, .pdf or .docx files found.")
        return

    chunks = chunk_documents(documents)
    count = add_documents(chunks, tenant_id=args.tenant_id)
    print(f"Ingested {file_count} files -> {count} chunks (tenant={args.tenant_id})")


if __name__ == "__main__":
    main()
