# Enterprise RAG Engine

Secure Retrieval-Augmented Generation service that connects unstructured corporate documents to LLMs — with per-tenant data isolation, pluggable vector stores and model providers, and no secrets ever committed to source control.

![Python](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)
![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://github.com/CyberAli-eng/enterprise-rag-engine/actions/workflows/ci.yml/badge.svg)

[![Demo: two tenants ask the same question; only the tenant that owns the document gets an answer](docs/demo.gif)](https://cyberali-eng.github.io/enterprise-rag-engine/#demo)

▶ **[Watch the 2-minute demo with voice-over](https://cyberali-eng.github.io/enterprise-rag-engine/#demo)** · [Project page & API docs](https://cyberali-eng.github.io/enterprise-rag-engine/) · Write-ups on DEV: [keeping tenants apart](https://dev.to/cyberalieng/multi-tenant-rag-stop-one-customers-documents-leaking-into-anothers-answers-4i3h), [the hole a reader found](https://dev.to/cyberalieng/a-reader-found-a-hole-in-my-multi-tenant-rag-heres-the-fix-1opf), [replacing documents safely](https://dev.to/cyberalieng/replacing-a-document-in-your-rag-app-is-a-race-i-lost-it-three-times-1fdj)

## Why this exists

Most RAG tutorials wire an LLM straight to a vector store with no auth, no tenant boundaries, and API keys hardcoded in a script. This project is the opposite: a small, honest reference implementation of what "production-grade" actually requires —

- **Secure by default** — API-key auth, rate limiting, CORS allow-list, file-size/type validation on uploads, zero secrets in source control.
- **Multi-tenant** — every chunk is stamped with a `tenant_id`; retrieval is filtered so one customer's documents never leak into another's answers, and API keys can be bound to the tenants they may access.
- **Provider-agnostic** — swap OpenAI ⇄ Llama-3 (via Groq/Together) ⇄ a **free local model via Ollama**, and Chroma ⇄ Pinecone, with one environment variable, no code changes.
- **Grounded answers** — the LLM is instructed to answer only from retrieved context and to cite sources; retrieved snippets are returned alongside every answer so claims are verifiable, not trusted blindly.
- **Actually tested** — a real pytest suite covers auth, tenant isolation, key-to-tenant binding and chunking, run in CI on every push, alongside automated secret-scanning.

## Architecture

```mermaid
flowchart LR
    subgraph Client
        U[User / App]
    end

    subgraph API["FastAPI Service"]
        AUTH["API Key Auth<br/>+ Rate Limiter"]
        ING["/ingest"]
        QRY["/query"]
        RAG["RAG Pipeline"]
    end

    subgraph Data["Data Layer"]
        CHUNK["Chunking<br/>(RecursiveCharacterTextSplitter)"]
        EMB["Embeddings<br/>(local MiniLM or OpenAI)"]
        VS[("Vector Store<br/>Chroma / Pinecone<br/>tenant-scoped")]
    end

    subgraph Model["LLM Layer"]
        LLM["Chat LLM<br/>OpenAI / Llama-3 via Groq / Together"]
    end

    U -- "files + tenant_id" --> AUTH
    U -- "question + tenant_id" --> AUTH
    AUTH --> ING
    AUTH --> QRY
    ING --> CHUNK --> EMB --> VS
    QRY --> RAG
    RAG -- "similarity_search(tenant filter)" --> VS
    VS -- "top-k chunks" --> RAG
    RAG -- "grounded prompt" --> LLM
    LLM -- "answer" --> RAG
    RAG -- "answer + cited sources" --> U
```

**Request flow:**
1. A client uploads documents to `POST /ingest` with a `tenant_id`. Files are validated (type, size), split into overlapping chunks, embedded, and upserted into the vector store with tenant metadata attached.
2. A client asks a question via `POST /query`. The question is embedded, the vector store returns the top-k chunks **filtered to that tenant only**, and those chunks are injected into a grounding prompt.
3. The LLM answers strictly from the provided context and is told to say so if the answer isn't in it — the response includes the source snippets it used, so the answer is auditable.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| API | FastAPI + Pydantic v2 | async, typed, auto-generated OpenAPI docs at `/docs` |
| Orchestration | LangChain | chunking, retriever, provider abstractions |
| LLM | OpenAI, Llama-3 (Groq/Together) *or* a local model via Ollama (all OpenAI-compatible) | swap via `LLM_PROVIDER` env var |
| Embeddings | sentence-transformers (local, free) *or* OpenAI | swap via `EMBEDDING_PROVIDER` |
| Vector store | Chroma (local/free-tier) *or* Pinecone (managed) | swap via `VECTOR_STORE` |
| Auth | API key header + in-memory rate limiter | good enough for a single-instance deployment |
| CI | GitHub Actions | pytest + TruffleHog secret scanning on every push |

## Run it free with a local model (Ollama)

No API keys and nothing leaves your machine. Needs Docker and about 2 GB of disk space for the model.

```bash
git clone https://github.com/CyberAli-eng/enterprise-rag-engine.git
cd enterprise-rag-engine
cp .env.example .env
# in .env set:
#   API_KEYS=<any secret you choose>
#   LLM_PROVIDER=ollama
#   LLM_MODEL=llama3.2:3b
#   OLLAMA_BASE_URL=http://ollama:11434/v1
docker compose --profile local up --build
```

The `local` profile starts Ollama and a one-shot `ollama-pull` service that downloads `OLLAMA_MODEL` (default `llama3.2:3b`) on first run. The API is on `http://localhost:8000` (docs at `/docs`). Then [ingest](#ingest-documents) and [ask](#ask-a-question) as below.

## Getting started locally

```bash
git clone https://github.com/CyberAli-eng/enterprise-rag-engine.git
cd enterprise-rag-engine
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env: set API_KEYS, and an LLM_PROVIDER + OPENAI_API_KEY (OpenAI, Groq or Together),
# or LLM_PROVIDER=ollama with a local Ollama running (no key needed)

uvicorn app.main:app --reload
```

Visit `http://localhost:8000/docs` for interactive API docs.

### Ingest documents

```bash
curl -X POST http://localhost:8000/ingest \
  -H "X-API-Key: <your key>" \
  -F "files=@sample_docs/acme/employee-handbook.md" \
  -F "tenant_id=acme"
```

Or bulk-ingest a folder without going through HTTP:

```bash
python scripts/ingest_cli.py ./sample_docs/globex --tenant-id globex
```

Supported files: `.txt`, `.md`, `.pdf` and `.docx`, up to 5 MB each and 20 files per request. PDF answers cite the page number. Scanned PDFs need OCR first: a file without any text is rejected, and if only some pages have no text, the response lists them in `pages_without_text`. Password-protected files are rejected. PDF and DOCX files are read in a separate process that is stopped after 30 seconds. On Linux, including the Docker image, it may also use at most 512 MB of memory; Windows and macOS have no memory limit.

Uploading a file again replaces the previous version of that file for that tenant, so answers don't mix old and new policies. Searches keep using the previous version until the new one is completely stored, then switch in one step. If an upload fails, the previous version stays. The server removes replaced text from the vector store within about two minutes (Chroma's file [keeps a copy for longer](#delete-a-document)). If the vector store takes more than 30 seconds to search, the search starts over, and after four slow tries `/query` returns a 502 instead of an incomplete answer.

Pinecone needs a moment before new text can be searched, normally a few seconds. An upload waits for that before it switches, so the request takes longer. After 30 seconds it switches anyway, and the document can be missing from answers until Pinecone catches up.

Which version is current is recorded in a small SQLite file, `uploads.db`, next to the Chroma data (change it with `UPLOAD_TABLE_PATH`). If the file is lost, no documents are lost, but old and new versions can both show up until the next upload of that document.

> **Several servers on one Pinecone index:** each has its own file for now, so after an upload the other servers can show both versions for a minute or two. If two servers upload the same document at the same moment, both versions can stay until its next upload.

> **Upgrading to 1.2:** documents stay searchable. The server now needs a folder it can write to, also with Pinecone; set `UPLOAD_TABLE_PATH` if the default doesn't work. Don't run 1.1 and 1.2 on the same data at the same time. If you go back to 1.1 and then return to 1.2, delete `uploads.db` first, or documents you uploaded in between can stay hidden.

> **Upgrading to 1.1:** earlier versions stored documents without a `tenant_id` under a tenant called `default`. Send `tenant_id=default` to keep reading them. Two cases aren't replaced automatically, so ingest them into a fresh collection or index: Pinecone chunks (they have random ids), and files the CLI loaded from subfolders (now named by path, such as `hr/leave.md`, instead of `leave.md`).

### Ask a question

```bash
curl -X POST http://localhost:8000/query \
  -H "X-API-Key: <your key>" \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days of annual leave do I get?", "tenant_id": "acme"}'
```

Each source in the answer carries the `upload_id` that `/ingest` returned for that file. Keep it next to answers you cache or show again, to see later which version they came from.

Now send the same question with `"tenant_id": "globex"`. The search only sees Globex's documents, so Acme's leave policy never reaches the model.

### Delete a document

```bash
curl -X POST http://localhost:8000/documents/delete \
  -H "X-API-Key: <your key>" \
  -H "Content-Type: application/json" \
  -d '{"source": "employee-handbook.md", "tenant_id": "acme"}'
```

`source` is the name the file was uploaded with. Searches that start after the response leave the document out. Uploads that were requested before the delete don't bring it back; later ones do. If there is no document with that name, the response is a 404. Any key that may upload for a tenant may also delete that tenant's documents.

Some things take longer, or need your attention:

- **Stored text** is removed from the vector store within about two minutes, or a little over an hour if it came from an upload that crashed.
- **Chroma** also keeps a copy in its database file until about 1,000 more chunks have been stored. Searches can't reach it, but somebody with access to the file can.
- **`uploads.db`** keeps hashes of the tenant and the document name, but no text. Keep the file on storage that survives a restart: if it is lost before the text is removed, the document shows up again and has to be deleted again.
- **Several servers on one Pinecone index:** the others can show the document until its text is removed. If one of them is uploading the same document at that moment, part of it can stay, so delete it again once that upload is done.
- **Pinecone text stored before 1.1** isn't found. Ingest into a fresh index instead, as described under "Upgrading to 1.1".

### Bind API keys to tenants

By default any valid key may pass any `tenant_id`, which suits a trusted backend calling the engine on behalf of its users. To give keys straight to customers, bind each key to its tenants:

```bash
API_KEYS=acme-key,globex-key,admin-key
API_KEY_TENANTS={"acme-key":["acme"],"globex-key":["globex"],"admin-key":["*"]}
STRICT_TENANT_BINDING=true   # reject any key without an entry
```

- A key may only ingest into and query its own tenants. Any other `tenant_id` returns **403** before a file is read or a search runs.
- A key bound to one tenant doesn't need to send `tenant_id`; it's filled in for it.
- A key bound to several tenants must say which one, or gets **400**. `"*"` means all tenants.
- `"*"` keys and keys without an entry must always send `tenant_id`, or get **400**. `STRICT_TENANT_BINDING=true` rejects keys without an entry.
- There is no fallback tenant: a request that forgets its tenant fails instead of returning a plausible answer from someone else's documents.

### Run tests

```bash
pytest -v
```

## Running with Docker

```bash
docker compose up --build                  # hosted LLM (OpenAI / Groq / Together)
docker compose --profile local up --build  # free local LLM via Ollama
```

## Deployment (free-tier friendly)

**Render / Railway (recommended for a quick live demo):**
1. Push this repo to GitHub.
2. Create a new Web Service, connect the repo, set build command `pip install -r requirements.txt` and start command `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
3. Add the same variables from `.env.example` in the dashboard's environment settings (never in the repo).
4. Keep `VECTOR_STORE=chroma` and `EMBEDDING_PROVIDER=local` for a fully free deployment — no external vector DB or embedding cost.
5. For an always-warm demo, use `LLM_PROVIDER=groq` (free tier, Llama-3, very low latency).

**AWS free tier:** build the Docker image, push to ECR, run on an EC2 `t2.micro` or App Runner; attach an EBS volume if you want the Chroma index to persist across restarts, or switch `VECTOR_STORE=pinecone` for managed persistence instead.

## Security notes

- No API key, database URL, or model credential is ever hardcoded — everything is read from environment variables via `app/config.py`.
- `.env` is git-ignored; only `.env.example` (placeholders) is committed.
- CI runs TruffleHog on every push to catch any credential that slips through review.
- When the in-memory rate limiter rejects a request with **429**, the `Retry-After` header gives the whole seconds to wait until the oldest request expires, rounded up to at least 1 second. If the limit is non-positive and no requests have been accepted, the header gives the full 60-second window as a retry hint.
- Per-tenant metadata filtering prevents cross-tenant document leakage at the retrieval layer, not just at the application layer. Every search is scoped to exactly one tenant, and a request that doesn't identify one is rejected.
- **Trust boundary:** by default API keys are service-level, so any valid key may pass any `tenant_id`. That fits a trusted backend calling the engine on behalf of its users. Before giving keys to end customers, [bind them to tenants](#bind-api-keys-to-tenants) with `API_KEY_TENANTS` and turn on `STRICT_TENANT_BINDING`.

## Roadmap

- [ ] Swap in-memory rate limiting for Redis when running multiple instances
- [ ] Add JWT-based user auth in front of the API-key service layer
- [x] Bind API keys to the tenants they may access
- [ ] Streaming responses (SSE) for the `/query` endpoint
- [x] PDF/DOCX ingestion support alongside `.txt`/`.md`

## Contributing

Contributions are welcome, including your first one. [CONTRIBUTING.md](CONTRIBUTING.md) explains the setup and the rules that keep tenants apart, and these [good first issues](https://github.com/CyberAli-eng/enterprise-rag-engine/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) are ready to pick up.

## License

MIT
