# Procurement & Invoice Intelligence Assistant

**Project Track:** Applied Generative AI, RAG & Agentic Workflows  
**Project Stage:** Completed Implementation  
**Status:** Scope implemented and verified with automated tests

## 1. Problem Statement

Procurement teams handle invoices, vendor records, purchase information, and policy documents across multiple formats. Manual processing makes it difficult to extract information consistently, identify discrepancies, and find supporting evidence.

This project builds an AI-assisted system that automates invoice understanding and provides evidence-grounded procurement intelligence.

## 2. Project Objectives

- Convert unstructured invoice documents into validated structured records.
- Identify missing information and potential inconsistencies.
- Retrieve relevant procurement policies and supporting documents.
- Answer procurement questions using grounded evidence and citations.
- Provide deterministic invoice/vendor operations and safely validated LLM-selected read-only invoice tools.
- Expose the system through a tested API.

## 3. Functional Scope

### 3.1 Document Ingestion
- Accept supported invoice and procurement document formats.
- Extract text and relevant tabular information.
- Preserve document identifiers and source metadata.

### 3.2 Structured Invoice Extraction

Extract:
- Invoice number
- Vendor name and identifier
- Invoice date and due date
- Line items and quantities
- Tax amounts
- Invoice total

Use Pydantic models and schema validation.

### 3.3 Invoice Validation
- Check required fields.
- Validate data types and formats.
- Check arithmetic consistency.
- Identify potential duplicate invoices.
- Report discrepancies without automatically approving invoices.

### 3.4 Hybrid Retrieval and RAG
- Chunk procurement documents.
- Generate dense embeddings.
- Implement BM25 lexical retrieval.
- Combine lexical and dense retrieval.
- Generate answers with source-grounded citations.
- Refuse when sufficient evidence is unavailable.

### 3.5 Agent Tools

Provide a deterministic safety router and validated tool execution:
- Deterministic invoice lookup, vendor lookup, and financial calculations.
- LLM-selected read-only invoice lookup and structured invoice queries for eligible general questions.
- Strict Pydantic argument validation and an explicit tool allowlist; reject unknown tools and invalid arguments.
- Keep payment, approval, release, and other write operations outside the agent.

### 3.6 Evaluation

Evaluate:
- Extraction accuracy.
- Retrieval precision and recall.
- Context Recall and Context Precision.
- Faithfulness and Answer Relevance where supported.
- Citation correctness.
- Tool execution correctness.

### 3.7 API

Provide FastAPI endpoints for:
- Invoice extraction.
- Document ingestion.
- Procurement questions.
- Invoice lookup.
- Vendor lookup.
- Health checks.

Support conversational context and streaming where appropriate.

## 4. Proposed Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.12 |
| LLM | Ollama and configurable cloud LLM |
| Validation | Pydantic |
| Embeddings | nomic-embed-text |
| Vector database | Qdrant |
| Lexical retrieval | BM25 |
| Structured storage | SQLite |
| Data processing | Pandas |
| API | FastAPI |
| Testing | Pytest |
| Code quality | Ruff |
| Packaging | Docker |

## 5. Non-Functional Requirements

- Reliable error handling.
- Input validation.
- Reproducible evaluation.
- Structured logging.
- Testable modular components.
- No secrets committed to source control.
- Clear separation between generated answers and deterministic calculations.

## 6. Safety and Operational Boundaries

- Do not invent invoice or vendor information.
- Include evidence for document-grounded answers.
- Refuse unsupported questions.
- Use deterministic code for financial calculations.
- Do not execute payments or approve invoices.
- Require human review for operational decisions.

## 7. Success Criteria

- Invoice data can be extracted into schema-valid records.
- Deliberately introduced inconsistencies can be detected.
- Hybrid retrieval returns relevant supporting documents.
- Answers contain verifiable citations.
- Structured tools return correct results.
- Automated tests cover core workflows and failure cases.
- Setup and execution are documented.

## 8. Day 15 Deliverables

1. Approved mini-project technical specification.
2. System architecture diagram.
3. Initial repository setup.

## 9. Implementation Plan (as executed)

Implementation proceeded incrementally:

1. Repository configuration and document fixtures.
2. Invoice parsing and structured extraction.
3. Validation and SQLite persistence.
4. Document ingestion and hybrid retrieval.
5. Grounded RAG and citation validation.
6. Deterministic tools, safety routing, and allowlisted LLM tool calling.
7. Evaluation and regression tests.
8. FastAPI integration and Docker packaging.