# System Architecture

## 1. High-Level Architecture

```mermaid
flowchart TD
    U["User / Procurement Team"] --> API["FastAPI Application"]

    API --> IR["Invoice Processing"]
    API --> RAG["Procurement Q&A"]
    API --> AG["Agent and Tool Router"]

    IR --> PARSE["Document Parser"]
    PARSE --> EXT["LLM Structured Extraction"]
    EXT --> VAL["Pydantic Validation"]
    VAL --> CHECK["Invoice Consistency Checks"]
    CHECK --> SQL[("SQLite Database")]

    RAG --> ING["Document Ingestion"]
    ING --> CHUNK["Text Chunking"]
    CHUNK --> EMB["Embedding Model"]
    EMB --> QDRANT[("Qdrant Vector Store")]
    CHUNK --> BM25["BM25 Index"]

    RAG --> RET["Hybrid Retriever"]
    QDRANT --> RET
    BM25 --> RET
    RET --> CTX["Evidence Context"]
    CTX --> LLM["LLM Answer Generation"]
    LLM --> CIT["Citation Validation"]
    CIT --> RESP["Grounded Response"]

    AG --> TOOLS["Deterministic Tools"]
    TOOLS --> LOOKUP["Invoice / Vendor Lookup"]
    TOOLS --> CALC["Financial Calculations"]
    LOOKUP --> SQL
    CALC --> SQL

    RESP --> API
    SQL --> API
    API --> U

    EVAL["Evaluation and Test Suite"] -.-> IR
    EVAL -.-> RAG
    EVAL -.-> AG
```

## 2. Main Components

| Component | Responsibility |
|---|---|
| FastAPI | Exposes application endpoints |
| Document Parser | Extracts text and tables from documents |
| LLM Extraction | Converts invoice content into structured fields |
| Pydantic | Validates extracted data against schemas |
| Invoice Checks | Detects missing fields, duplicates, and arithmetic inconsistencies |
| SQLite | Stores structured invoice and vendor records |
| Chunking | Splits procurement documents into retrieval units |
| Embedding Model | Generates dense document vectors |
| Qdrant | Stores and retrieves dense vectors |
| BM25 | Performs lexical document retrieval |
| Hybrid Retriever | Combines lexical and dense search results |
| LLM Answer Generation | Produces evidence-grounded answers |
| Citation Validation | Checks references to retrieved evidence |
| Deterministic Tools | Performs lookups and financial calculations |
| Evaluation Suite | Tests extraction, retrieval, answers, and tools |

## 3. Main Data Flows

### Flow A — Invoice Processing

1. User submits an invoice.
2. Parser extracts document text and tables.
3. LLM extracts structured invoice fields.
4. Pydantic validates the extracted structure.
5. Validation checks identify missing fields and inconsistencies.
6. Validated records and review findings are stored in SQLite.

### Flow B — Procurement Question Answering

1. User submits a procurement question.
2. The system retrieves relevant policy and supporting documents.
3. BM25 and Qdrant provide lexical and dense retrieval results.
4. Hybrid retrieval combines the results.
5. The LLM generates an answer using retrieved evidence.
6. Citation validation checks the supporting references.
7. The API returns the grounded answer.

### Flow C — Deterministic Tools

1. User asks for an invoice or vendor lookup.
2. The agent selects an appropriate deterministic tool.
3. The tool queries SQLite or performs a calculation.
4. The result is returned through the API.

## 4. Design Boundaries

- LLMs handle language understanding and structured extraction.
- Python performs deterministic validation and financial calculations.
- SQLite is the source of truth for structured records.
- Qdrant and BM25 support document retrieval.
- Answers must not invent supporting evidence.
- Payments and invoice approvals remain outside the system.
- Human review is required for operational decisions.

## 5. Implementation Status

**Current stage:** Implemented and verified across all core flows.

All components shown above—document parsing, LLM structured extraction, Pydantic validation, SQLite persistence, Qdrant/BM25 hybrid retrieval, citation-validated RAG, deterministic tools, agent routing, evaluation suite, FastAPI streaming endpoints, and Docker packaging—are implemented and covered by automated tests.