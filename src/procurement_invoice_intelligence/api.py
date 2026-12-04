import inspect
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Any

import anyio
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from procurement_invoice_intelligence.application import (
    ApplicationServices,
    create_application_services,
)
from procurement_invoice_intelligence.extraction import InvoiceExtractionError
from procurement_invoice_intelligence.ingestion import DocumentParseError
from procurement_invoice_intelligence.logging_utils import configure_logging
from procurement_invoice_intelligence.observability import RequestTracingMiddleware
from procurement_invoice_intelligence.rag import RAGError
from procurement_invoice_intelligence.rate_limit import RateLimitMiddleware
from procurement_invoice_intelligence.settings import Settings, get_settings
from procurement_invoice_intelligence.storage import (
    ConversationStore,
    ConversationTurn,
)
from procurement_invoice_intelligence.tools import InvoiceLookupTool, InvoiceQueryTool

_STREAM_END = object()


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, gt=0)
    conversation_id: str | None = Field(default=None, min_length=1)
    history: list[ConversationTurn] | None = None


class AgentQuestionRequest(BaseModel):
    question: str = Field(min_length=1)
    conversation_id: str | None = Field(default=None, min_length=1)
    history: list[ConversationTurn] | None = None


def _accepts_history(callable_obj: Any) -> bool:
    try:
        params = inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return False

    return "history" in params or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def _extract_turn_entities(
    data: dict[str, Any] | None,
) -> tuple[str | None, str | None]:
    if not isinstance(data, dict):
        return None, None

    invoice_number = data.get("invoice_number")
    vendor_name = None

    invoices = data.get("invoices")
    if isinstance(invoices, list) and invoices:
        first_invoice = invoices[0].get("invoice", {})
        if not invoice_number:
            invoice_number = first_invoice.get("invoice_number")
        vendor_name = first_invoice.get("vendor_name")

    filters = data.get("filters")
    if not vendor_name and isinstance(filters, dict):
        vendor_name = filters.get("vendor_name")

    return invoice_number, vendor_name


async def _iterate_in_thread[T](iterator: Iterator[T]) -> AsyncIterator[T]:
    while True:
        item = await anyio.to_thread.run_sync(next, iterator, _STREAM_END)
        if item is _STREAM_END:
            break
        yield item  # type: ignore[misc]


def create_app(
    settings: Settings | None = None,
    services: ApplicationServices | None = None,
) -> FastAPI:
    configure_logging()
    configuration = settings or get_settings()
    owns_services = services is None
    application_services = services or create_application_services(configuration)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owns_services:
                try:
                    application_services.vector_store.close()
                finally:
                    application_services.client.close()

    app = FastAPI(
        title=configuration.app_name,
        version=configuration.api_version,
        description=(
            "Invoice extraction, document ingestion, and grounded question answering."
        ),
        lifespan=lifespan,
    )

    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    async def dashboard() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    if configuration.rate_limit_enabled:
        app.add_middleware(
            RateLimitMiddleware,
            max_requests=configuration.rate_limit_requests,
            window_seconds=configuration.rate_limit_window_seconds,
        )

    # Added last so it is outermost: request IDs also cover rate-limited replies.
    app.add_middleware(RequestTracingMiddleware)

    app.state.services = application_services
    invoice_lookup = InvoiceLookupTool(application_services.repository)
    invoice_query = InvoiceQueryTool(application_services.repository)
    conversation_store = getattr(
        application_services, "conversation_store", None
    ) or ConversationStore(":memory:")

    def _resolve_history(
        conversation_id: str | None,
        explicit_history: list[ConversationTurn] | None,
    ) -> tuple[ConversationTurn, ...]:
        if explicit_history:
            return tuple(explicit_history)
        if conversation_id:
            return conversation_store.get_history(conversation_id)
        return ()

    def _record_rag_turns(
        conversation_id: str | None,
        question: str,
        answer: str,
    ) -> None:
        if not conversation_id:
            return
        conversation_store.append_turn(
            conversation_id,
            ConversationTurn(role="user", content=question),
        )
        conversation_store.append_turn(
            conversation_id,
            ConversationTurn(role="assistant", content=answer),
        )

    def _record_agent_turns(
        conversation_id: str | None,
        question: str,
        result: Any,
    ) -> None:
        if not conversation_id:
            return
        invoice_number, vendor_name = _extract_turn_entities(
            getattr(result, "data", None)
        )
        conversation_store.append_turn(
            conversation_id,
            ConversationTurn(
                role="user",
                content=question,
                invoice_number=invoice_number,
                vendor_name=vendor_name,
            ),
        )
        conversation_store.append_turn(
            conversation_id,
            ConversationTurn(
                role="assistant",
                content=result.message,
                route=str(result.route),
                invoice_number=invoice_number,
                vendor_name=vendor_name,
            ),
        )

    @app.get("/health", tags=["Health"])
    async def health_check() -> dict[str, str]:
        return {
            "status": "ok",
            "application": configuration.app_name,
            "version": configuration.api_version,
        }

    @app.get("/health/ready", tags=["Health"])
    async def readiness_check() -> JSONResponse:
        """Dependency-aware readiness: SQLite and the vector store."""
        checks: dict[str, str] = {}

        def _check_database() -> None:
            repository = getattr(application_services, "repository", None)
            if repository is None:
                raise RuntimeError("repository not configured")
            repository.find_by_invoice_number("__readiness_probe__")

        def _check_vector_store() -> None:
            store = getattr(application_services, "vector_store", None)
            if store is None:
                raise RuntimeError("vector store not configured")
            if not store.client.collection_exists(configuration.qdrant_collection):
                raise RuntimeError("collection missing")

        for name, check in (
            ("database", _check_database),
            ("vector_store", _check_vector_store),
        ):
            try:
                await anyio.to_thread.run_sync(check)
                checks[name] = "ok"
            except Exception as exc:  # noqa: BLE001 - report, never raise
                checks[name] = f"unavailable: {type(exc).__name__}"

        ready = all(value == "ok" for value in checks.values())
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ready" if ready else "degraded", "checks": checks},
        )

    @app.post("/invoices/extract", tags=["Invoices"])
    async def extract_invoice(file: Annotated[UploadFile, File()]) -> dict:
        suffix = Path(file.filename or "").suffix.lower()

        if suffix not in {".pdf", ".docx", ".txt"}:
            raise HTTPException(
                status_code=415,
                detail="Unsupported file type. Upload a PDF, DOCX, or TXT file.",
            )

        temporary_path = None

        try:
            with NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
                temporary_path = Path(temporary_file.name)
                while content := await file.read(1024 * 1024):
                    temporary_file.write(content)

            result = await anyio.to_thread.run_sync(
                application_services.invoice_pipeline.process,
                temporary_path,
            )
            return result.model_dump(mode="json")

        except (DocumentParseError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except InvoiceExtractionError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            await file.close()

    @app.post("/documents/ingest", tags=["Documents"])
    async def ingest_document(file: Annotated[UploadFile, File()]) -> dict:
        suffix = Path(file.filename or "").suffix.lower()

        if suffix not in {".pdf", ".docx", ".txt"}:
            raise HTTPException(
                status_code=415,
                detail="Unsupported file type. Upload a PDF, DOCX, or TXT file.",
            )

        temporary_path = None

        try:
            with NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
                temporary_path = Path(temporary_file.name)
                while content := await file.read(1024 * 1024):
                    temporary_file.write(content)

            result = await anyio.to_thread.run_sync(
                application_services.document_ingestion.ingest,
                temporary_path,
            )
            await anyio.to_thread.run_sync(
                application_services.retrieval_service.refresh
            )
            return result.model_dump(mode="json")

        except (DocumentParseError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail="Document ingestion failed.",
            ) from exc
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            await file.close()

    @app.get("/invoices/lookup", tags=["Invoices"])
    async def lookup_invoice(invoice_number: str) -> dict:
        try:
            result = await anyio.to_thread.run_sync(
                invoice_lookup.by_invoice_number,
                invoice_number,
            )
            return result.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/vendors/lookup", tags=["Invoices"])
    async def lookup_vendor_invoices(vendor_name: str) -> dict:
        try:
            result = await anyio.to_thread.run_sync(
                invoice_lookup.by_vendor,
                vendor_name,
            )
            return result.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/invoices/summary", tags=["Invoices"])
    async def invoice_summary() -> dict[str, Any]:
        groups = await anyio.to_thread.run_sync(
            invoice_query.summarize_by_currency_and_vendor
        )
        return {"groups": groups}

    @app.post("/questions", tags=["Questions"])
    async def ask_question(request: QuestionRequest) -> dict:
        try:
            history = await anyio.to_thread.run_sync(
                _resolve_history,
                request.conversation_id,
                request.history,
            )

            def _run_rag() -> Any:
                if history and _accepts_history(application_services.rag.ask):
                    return application_services.rag.ask(
                        question=request.question,
                        top_k=request.top_k,
                        history=history,
                    )
                return application_services.rag.ask(
                    question=request.question,
                    top_k=request.top_k,
                )

            result = await anyio.to_thread.run_sync(_run_rag)
            payload = result.model_dump(mode="json")
            if request.conversation_id:
                answer_text = getattr(result, "answer", None) or payload.get(
                    "answer", ""
                )
                if answer_text:
                    await anyio.to_thread.run_sync(
                        _record_rag_turns,
                        request.conversation_id,
                        request.question,
                        answer_text,
                    )
                payload["conversation_id"] = request.conversation_id
            return payload
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RAGError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/questions/stream", tags=["Questions"])
    async def stream_question(request: QuestionRequest) -> StreamingResponse:
        if not request.question.strip():
            raise HTTPException(status_code=422, detail="Question must not be empty.")

        history = await anyio.to_thread.run_sync(
            _resolve_history,
            request.conversation_id,
            request.history,
        )

        async def event_generator() -> AsyncIterator[str]:
            try:
                if hasattr(application_services.rag, "stream_ask"):
                    stream_fn = application_services.rag.stream_ask
                    if history and _accepts_history(stream_fn):
                        stream = stream_fn(
                            question=request.question,
                            top_k=request.top_k,
                            history=history,
                        )
                    else:
                        stream = stream_fn(
                            question=request.question,
                            top_k=request.top_k,
                        )

                    async for item in _iterate_in_thread(stream):
                        if item.event == "delta" and item.delta:
                            yield _format_sse("delta", {"delta": item.delta})
                        elif item.event == "done" and item.response is not None:
                            await anyio.to_thread.run_sync(
                                _record_rag_turns,
                                request.conversation_id,
                                request.question,
                                item.response.answer,
                            )
                            done_payload = item.response.model_dump(mode="json")
                            if request.conversation_id:
                                done_payload["conversation_id"] = (
                                    request.conversation_id
                                )
                            yield _format_sse("done", done_payload)
                else:

                    def _run_rag() -> Any:
                        if history and _accepts_history(application_services.rag.ask):
                            return application_services.rag.ask(
                                question=request.question,
                                top_k=request.top_k,
                                history=history,
                            )
                        return application_services.rag.ask(
                            question=request.question,
                            top_k=request.top_k,
                        )

                    result = await anyio.to_thread.run_sync(_run_rag)
                    await anyio.to_thread.run_sync(
                        _record_rag_turns,
                        request.conversation_id,
                        request.question,
                        result.answer,
                    )
                    yield _format_sse("delta", {"delta": result.answer})
                    done_payload = result.model_dump(mode="json")
                    if request.conversation_id:
                        done_payload["conversation_id"] = request.conversation_id
                    yield _format_sse("done", done_payload)
            except (ValueError, RAGError) as exc:
                yield _format_sse("error", {"detail": str(exc)})

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.post("/agent/ask", tags=["Agent"])
    async def agent_ask(request: AgentQuestionRequest) -> dict:
        agent = getattr(application_services, "agent", None)

        if agent is None:
            raise HTTPException(
                status_code=503,
                detail="The agent service is not configured.",
            )

        try:
            history = await anyio.to_thread.run_sync(
                _resolve_history,
                request.conversation_id,
                request.history,
            )

            def _run_agent() -> Any:
                if history and _accepts_history(agent.answer):
                    return agent.answer(request.question, history=history)
                return agent.answer(request.question)

            result = await anyio.to_thread.run_sync(_run_agent)
            await anyio.to_thread.run_sync(
                _record_agent_turns,
                request.conversation_id,
                request.question,
                result,
            )
            payload = result.model_dump(mode="json")
            if request.conversation_id:
                payload["conversation_id"] = request.conversation_id
            return payload
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RAGError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/agent/ask/stream", tags=["Agent"])
    async def agent_stream_ask(request: AgentQuestionRequest) -> StreamingResponse:
        agent = getattr(application_services, "agent", None)

        if agent is None:
            raise HTTPException(
                status_code=503,
                detail="The agent service is not configured.",
            )

        if not request.question.strip():
            raise HTTPException(status_code=422, detail="Question must not be empty.")

        history = await anyio.to_thread.run_sync(
            _resolve_history,
            request.conversation_id,
            request.history,
        )

        async def event_generator() -> AsyncIterator[str]:
            try:
                if hasattr(agent, "stream_answer"):
                    stream_fn = agent.stream_answer
                    if history and _accepts_history(stream_fn):
                        stream = stream_fn(request.question, history=history)
                    else:
                        stream = stream_fn(request.question)

                    async for item in _iterate_in_thread(stream):
                        if item.event == "route" and item.route is not None:
                            yield _format_sse("route", {"route": str(item.route)})
                        elif item.event == "delta" and item.delta:
                            yield _format_sse("delta", {"delta": item.delta})
                        elif item.event == "done" and item.response is not None:
                            await anyio.to_thread.run_sync(
                                _record_agent_turns,
                                request.conversation_id,
                                request.question,
                                item.response,
                            )
                            done_payload = item.response.model_dump(mode="json")
                            if request.conversation_id:
                                done_payload["conversation_id"] = (
                                    request.conversation_id
                                )
                            yield _format_sse("done", done_payload)
                else:

                    def _run_agent() -> Any:
                        if history and _accepts_history(agent.answer):
                            return agent.answer(request.question, history=history)
                        return agent.answer(request.question)

                    result = await anyio.to_thread.run_sync(_run_agent)
                    await anyio.to_thread.run_sync(
                        _record_agent_turns,
                        request.conversation_id,
                        request.question,
                        result,
                    )
                    yield _format_sse("route", {"route": str(result.route)})
                    yield _format_sse("delta", {"delta": result.message})
                    done_payload = result.model_dump(mode="json")
                    if request.conversation_id:
                        done_payload["conversation_id"] = request.conversation_id
                    yield _format_sse("done", done_payload)
            except (ValueError, RAGError) as exc:
                yield _format_sse("error", {"detail": str(exc)})

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.get("/conversations/{conversation_id}", tags=["Conversations"])
    async def get_conversation_history(conversation_id: str) -> dict[str, Any]:
        try:
            turns = await anyio.to_thread.run_sync(
                conversation_store.get_history,
                conversation_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return {
            "conversation_id": conversation_id,
            "turns": [turn.model_dump(mode="json") for turn in turns],
        }

    @app.delete("/conversations/{conversation_id}", tags=["Conversations"])
    async def delete_conversation_history(conversation_id: str) -> dict[str, Any]:
        try:
            deleted = await anyio.to_thread.run_sync(
                conversation_store.clear,
                conversation_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return {
            "conversation_id": conversation_id,
            "deleted_turns": deleted,
        }

    return app
