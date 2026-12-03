# Procurement & Invoice Intelligence Assistant

An AI-assisted procurement system for invoice extraction, validation, document retrieval, and evidence-grounded question answering.

**Project Track:** Applied Generative AI, RAG & Agentic Workflows  
**Status:** Implemented and tested across extraction, validation, hybrid RAG, agent routing, evaluation, FastAPI streaming, and Docker packaging.

## Project Overview

The Procurement & Invoice Intelligence Assistant helps procurement teams understand invoice documents, identify potential inconsistencies, retrieve relevant procurement policies, and answer questions using supporting evidence.

The system combines LLM-based document understanding with deterministic Python validation, hybrid retrieval, structured SQLite storage, deterministic agent tools, and FastAPI endpoints.

## Implemented Capabilities

- Invoice document parsing (`.pdf`, `.docx`, `.txt`) and structured LLM extraction.
- Pydantic-based schema validation (`InvoiceRecord`, `InvoiceLineItem`).
- Deterministic invoice consistency checks (`LINE_TOTAL_MISMATCH`, `SUBTOTAL_MISMATCH`, `INVOICE_TOTAL_MISMATCH`, `DUE_DATE_BEFORE_INVOICE_DATE`) and duplicate detection (`POTENTIAL_DUPLICATE_INVOICE`).
- Procurement document ingestion, deterministic chunking, and dense vector storage in Qdrant.
- Hybrid retrieval combining BM25 lexical search and Qdrant dense vector search via Reciprocal Rank Fusion (RRF).
- Evidence-grounded RAG answers with strict citation validation and abstention when evidence is insufficient.
- Deterministic invoice/vendor lookup and financial calculation tools, plus structured invoice queries.
- Deterministic safety router with payment/approval refusals; eligible general questions can use LLM-selected, read-only invoice tools with strict Pydantic argument validation and an explicit tool allowlist.
- Evaluation metrics and reproducible offline evaluation runner (`extraction`, `retrieval`, `routing`, `tool_execution`, `citations`, `faithfulness`, `answer_relevance`).
- FastAPI endpoints with SQLite-backed conversation context and SSE streaming support.
- Structured JSON logging and Docker packaging.

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| LLM runtime | Ollama / OpenAI-compatible cloud LLM |
| Structured validation | Pydantic |
| Embeddings | nomic-embed-text |
| Vector database | Qdrant |
| Lexical retrieval | BM25 (`rank-bm25`) |
| Database | SQLite |
| Data processing | Pandas |
| API | FastAPI + Uvicorn |
| Testing | Pytest |
| Code quality | Ruff |
| Packaging | Docker |

## Repository Structure

```text
procurement-invoice-intelligence/
├── docs/
│   ├── PROJECT_SPEC.md
│   └── ARCHITECTURE.md
├── samples/
│   ├── expected_results.json
│   ├── invoices/
│   └── policies/
├── src/procurement_invoice_intelligence/
│   ├── agent/
│   ├── evaluation/
│   ├── extraction/
│   ├── ingestion/
│   ├── models/
│   ├── pipeline/
│   ├── rag/
│   ├── retrieval/
│   ├── storage/
│   ├── tools/
│   ├── validation/
│   ├── api.py
│   ├── application.py
│   ├── logging_utils.py
│   └── settings.py
├── tests/
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── pyproject.toml
└── README.md
```

## Documentation

- [Project Specification](docs/PROJECT_SPEC.md)
- [System Architecture](docs/ARCHITECTURE.md)

## Known Limitations (read before relying on results)

- **Reranker:** by default `CrossEncoderReranker` uses a deterministic lexical
  scorer (term/bigram/phrase overlap). Set `PII_RERANKER_MODEL`
  (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`) and install
  `pip install ".[rerank]"` to use a real neural cross-encoder.
- **"Semantic" chunking** groups sentences by bag-of-words cosine, not embeddings.
- **Offline evaluation** (`python -m procurement_invoice_intelligence.evaluation`)
  uses a deterministic stub LLM and hash embeddings. It is a regression test of
  the pipeline wiring, not a measure of real model answer quality. Faithfulness
  and answer-relevance are token-overlap heuristics, not LLM-judge scores.
- **Agent tool selection:** deterministic routing handles explicit invoice/vendor/calculation requests and safety refusals. For eligible general questions, an LLM may select only the allowlisted read-only invoice lookup and structured invoice query tools. Tool arguments are validated with Pydantic; financial calculations remain deterministic Python operations.
- **Concurrency:** the app uses the synchronous OpenAI client (streaming runs in
  a worker thread), and embedded Qdrant supports a single process only.
- **TTFT:** only streaming calls measure Time-to-First-Token. Non-streaming
  results set `ttft_measured=false` and benchmarks report `null` for TTFT.

## Observability

- Every request gets an `X-Request-ID` (a safe caller-supplied one is reused);
  the ID is attached to all JSON log lines, with a `request_completed` access
  log (method, path, status, duration).
- `GET /health` is liveness. `GET /health/ready` checks SQLite and the vector
  store and returns 503 when degraded.

## Safety and Operational Boundaries

- Financial calculations use deterministic Python (`Decimal`) code.
- Document-grounded answers require verifiable citations (`[S1]`, `[S2]`, ...).
- Unsupported questions abstain rather than inventing facts.
- Invoice discrepancies and duplicates are flagged for review.
- The system refuses requests to execute payments or approve invoices.
- Human review remains necessary for operational decisions.

## Getting Started

### 1. Local Installation

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

### 2. Run the FastAPI Application

```bash
uvicorn procurement_invoice_intelligence.api:create_app --factory --host 127.0.0.1 --port 8000
# or:
python -m procurement_invoice_intelligence
```

Then open `http://127.0.0.1:8000/docs` (or `http://localhost:8000/docs`).

### 3. API Endpoints

- `GET /health` — Liveness and version metadata
- `GET /health/ready` — Readiness (SQLite and vector store checks)
- `POST /invoices/extract` — Parse, extract, validate, and store an uploaded invoice (`.pdf`, `.docx`, `.txt`)
- `POST /documents/ingest` — Parse, chunk, embed, and index a procurement document
- `GET /invoices/lookup?invoice_number=...` — Deterministic lookup by invoice number
- `GET /vendors/lookup?vendor_name=...` — Deterministic lookup by vendor name
- `GET /invoices/summary` — Pandas-backed currency/vendor summary over stored invoices
- `POST /questions` — Evidence-grounded policy Q&A (supports `conversation_id` and `history`)
- `POST /questions/stream` — Server-Sent Events (SSE) streaming policy Q&A
- `POST /agent/ask` — Routed agent endpoint across safety refusals, deterministic tools, eligible LLM-selected read-only invoice tools, and grounded RAG (supports `conversation_id` and `history`)
- `POST /agent/ask/stream` — Server-Sent Events (SSE) streaming agent endpoint
- `GET /conversations/{conversation_id}` & `DELETE /conversations/{conversation_id}` — Inspect or clear conversation history

### 4. Run Evaluation & Tests

```bash
# Reproducible offline evaluation suite over samples/
python -m procurement_invoice_intelligence.evaluation

# Automated tests and linting
pytest --cov
ruff check src tests
```

### 5. Run with Docker

```bash
docker build -t procurement-invoice-intelligence .
docker run --rm -p 8000:8000 --env-file .env procurement-invoice-intelligence
# or with Docker Compose:
docker compose up --build
```
