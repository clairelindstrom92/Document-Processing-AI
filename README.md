# doc-intel

A production-quality **Retrieval-Augmented Generation (RAG)** API built with
FastAPI.  Upload PDFs and plain-text files, then query them in natural language.

```
POST /docs          ← ingest a document
POST /query         ← ask a question
GET  /docs/{id}     ← inspect document metadata
GET  /health        ← liveness probe
```

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                        FastAPI                          │
│  POST /docs                         POST /query         │
│      │                                   │             │
│  document_processor              run_rag()             │
│  (pypdf / utf-8)                     │                 │
│      │ chunks                  embed query             │
│      ▼                              │                  │
│  provider.embed()            VectorStore.search()      │
│      │ vectors                     │ top-k faiss IDs   │
│      ▼                             ▼                   │
│  VectorStore.add_batch()    SQLite Chunk lookup        │
│  (FAISS IndexFlatIP)               │ chunk text        │
│      │ faiss_ids             provider.complete()       │
│      ▼                             │ answer            │
│  SQLite (Document + Chunk)         ▼                   │
│                            QueryResponse               │
└─────────────────────────────────────────────────────────┘
```

**Key design decisions**

| Concern | Choice | Rationale |
|---|---|---|
| Vector index | FAISS `IndexFlatIP` | Exact cosine search; simple; persists to two files |
| Metadata store | SQLite + SQLAlchemy async | Zero-dependency server; trivially swapped for Postgres |
| Embeddings / chat | OpenAI adapter behind `LLMProvider` ABC | Swap to Azure, Cohere, Ollama by adding one class |
| Chunking | Character-based with word-boundary snap | Deterministic; no tokenizer dependency |
| Async | `asyncio.to_thread` for FAISS/pypdf | Keeps FastAPI event loop unblocked |

---

## Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.12+ |
| pip / uv | any recent |
| OpenAI API key | required for default provider |

`faiss-cpu` ships as a wheel on Linux and macOS.  On Windows install it via
`pip install faiss-cpu` (pre-built wheel available for CPython 3.12).

---

## Setup

```bash
# 1. Clone / enter the project
cd doc-intel

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-proj-...
```

---

## Run

```bash
uvicorn app.main:app --reload
```

The server starts on **http://localhost:8000**.

Interactive docs: **http://localhost:8000/docs**

---

## Demo walkthrough

The following commands use `curl` and `jq`.

### 1. Health check

```bash
curl http://localhost:8000/health
# {"status":"ok","version":"0.1.0","provider":"openai"}
```

### 2. Upload a PDF

```bash
curl -s -X POST http://localhost:8000/docs \
  -F "file=@/path/to/your/document.pdf" | jq
```

```json
{
  "doc_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "filename": "document.pdf",
  "chunk_count": 42,
  "page_count": 10
}
```

Save the `doc_id`:

```bash
DOC_ID="3fa85f64-5717-4562-b3fc-2c963f66afa6"
```

### 3. Upload a plain-text file

```bash
curl -s -X POST http://localhost:8000/docs \
  -F "file=@notes.txt;type=text/plain" | jq
```

### 4. Query across all documents

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main conclusions?"}' | jq
```

```json
{
  "answer": "The main conclusions are ...",
  "citations": [
    {"doc_id": "3fa8...", "chunk_id": "abc1...", "page": 7}
  ],
  "used_chunks": [
    {"chunk_id": "abc1...", "doc_id": "3fa8...", "content": "...", "page": 7, "score": 0.91}
  ]
}
```

### 5. Query restricted to one document

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"Summarise section 3.\", \"doc_ids\": [\"$DOC_ID\"]}" | jq
```

### 6. Inspect document metadata

```bash
curl -s http://localhost:8000/docs/$DOC_ID | jq
```

---

## Configuration reference

All settings are read from environment variables (or a `.env` file).

| Variable | Default | Description |
|---|---|---|
| `DEBUG` | `false` | Enable verbose SQL logging + dev log renderer |
| `LOG_LEVEL` | `INFO` | Python log level |
| `DATA_DIR` | `data` | Directory for SQLite DB and FAISS files |
| `DATABASE_URL` | `sqlite+aiosqlite:///data/doc_intel.db` | SQLAlchemy async URL |
| `FAISS_INDEX_PATH` | `data/faiss.index` | Persisted FAISS index |
| `FAISS_MAP_PATH` | `data/faiss_id_map.json` | FAISS-id → chunk-UUID map |
| `CHUNK_SIZE` | `512` | Max characters per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap characters between adjacent chunks |
| `LLM_PROVIDER` | `openai` | Provider key (`openai` only for now) |
| `OPENAI_API_KEY` | *(required)* | OpenAI secret key |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Override for Azure / local proxy |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model name |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Chat-completion model name |
| `TOP_K` | `5` | Number of nearest neighbours to retrieve from FAISS |
| `MAX_CONTEXT_CHUNKS` | `10` | Hard cap on chunks fed to the LLM |

---

## Tests

```bash
pip install -r requirements.txt   # includes dev deps
pytest -v
```

Tests are fully hermetic: they use an in-memory SQLite database and mock out
the OpenAI provider and FAISS vector store, so no API key is needed.

---

## Adding a new provider

1. Create `app/providers/my_provider.py` and subclass `LLMProvider`:

```python
from app.providers.base import LLMProvider

class MyProvider(LLMProvider):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        ...

    async def complete(self, system_prompt: str, user_prompt: str) -> str:
        ...
```

2. Register it in `app/dependencies.py`:

```python
elif settings.llm_provider == "my_provider":
    from app.providers.my_provider import MyProvider
    return MyProvider(settings)
```

3. Set `LLM_PROVIDER=my_provider` in `.env`.

---

## Project structure

```
doc-intel/
├── app/
│   ├── main.py                 # FastAPI app + lifespan
│   ├── config.py               # Pydantic Settings
│   ├── database.py             # SQLAlchemy async engine
│   ├── models.py               # Document + Chunk ORM models
│   ├── schemas.py              # Pydantic request/response schemas
│   ├── dependencies.py         # FastAPI dependency functions
│   ├── logging_config.py       # structlog setup
│   ├── providers/
│   │   ├── base.py             # LLMProvider ABC
│   │   └── openai_provider.py  # OpenAI implementation
│   ├── routers/
│   │   ├── docs.py             # POST /docs, GET /docs/{id}
│   │   └── query.py            # POST /query
│   └── services/
│       ├── chunker.py          # Overlapping character chunker
│       ├── document_processor.py  # PDF + text parsing
│       ├── vector_store.py     # Thread-safe FAISS wrapper
│       └── rag.py              # Full RAG pipeline
├── tests/
│   ├── conftest.py             # Fixtures (in-memory DB, mocks, client)
│   ├── test_docs.py            # Document endpoint tests
│   └── test_query.py          # Query endpoint tests
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```
