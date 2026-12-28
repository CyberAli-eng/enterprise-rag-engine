# Contributing

Thanks for helping. Bug reports, fixes, tests and documentation are all welcome.

New here? Pick a [good first issue](https://github.com/CyberAli-eng/enterprise-rag-engine/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) and leave a comment so two people don't work on the same thing. For anything larger, open an issue first so we can agree on the approach.

## Set up

You need Python 3.11.

```bash
git clone https://github.com/CyberAli-eng/enterprise-rag-engine.git
cd enterprise-rag-engine
python -m venv venv
source venv/bin/activate      # Windows PowerShell: venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If you plan to open a pull request, fork the repository first and clone your fork.

On Windows, if importing `torch` fails with a "DLL load failed" error, try an older version: `pip install torch==2.5.1`.

## Run the tests

```bash
pytest
```

The tests use fake embeddings and a fake LLM, so they need no API key, no model download and no `.env` file.

To run the real service, follow [Getting started locally](README.md#getting-started-locally).

## Where things are

| Path | What it does |
| --- | --- |
| `app/api/` | HTTP routes |
| `app/core/security.py` | API keys, tenant authorization, rate limiting |
| `app/services/parsing.py`, `extract.py` | Reading uploaded files; `extract.py` runs in a separate process |
| `app/services/vector_store.py` | Storing, replacing and searching chunks |
| `app/services/rag_pipeline.py` | Building the prompt and the answer |
| `scripts/ingest_cli.py` | Loading a folder without the HTTP API |

## Rules that keep tenants apart

1. Every read and write names exactly one tenant. If the tenant is missing, fail; never fall back to a default or search everything.
2. Anything that keeps text between requests, such as a cache, needs the tenant in its key.
3. Uploaded files are untrusted. New file types need a limit on size and time, and a test with a damaged file.

## Pull requests

- Keep each pull request to one change.
- For a bug, add a test that fails without your fix.
- Update the README when behaviour or settings change.
- CI runs the tests and a secret scan, and both must pass.

## Security problems

Please don't describe a vulnerability in a public issue. Open an issue that only says you have a security report, and we'll arrange a private way to share it.
