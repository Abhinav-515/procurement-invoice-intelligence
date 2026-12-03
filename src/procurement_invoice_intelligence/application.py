from dataclasses import dataclass

from openai import OpenAI

from procurement_invoice_intelligence.agent import AgentService
from procurement_invoice_intelligence.ingestion.document_chunker import (
    DocumentChunker,
)
from procurement_invoice_intelligence.ingestion.document_ingestion import (
    DocumentIngestionService,
)
from procurement_invoice_intelligence.pipeline import InvoicePipeline
from procurement_invoice_intelligence.rag.grounded_rag import GroundedRAG
from procurement_invoice_intelligence.retrieval.embeddings import EmbeddingClient
from procurement_invoice_intelligence.retrieval.reranker import (
    CrossEncoderReranker,
    load_cross_encoder_scorer,
)
from procurement_invoice_intelligence.retrieval.retrieval_service import (
    RetrievalService,
)
from procurement_invoice_intelligence.retrieval.semantic_retriever import (
    SemanticRetriever,
)
from procurement_invoice_intelligence.retrieval.vector_store import (
    QdrantVectorStore,
)
from procurement_invoice_intelligence.settings import Settings, get_settings
from procurement_invoice_intelligence.storage import (
    ConversationStore,
    InvoiceRepository,
)


@dataclass
class ApplicationServices:
    invoice_pipeline: InvoicePipeline
    document_ingestion: DocumentIngestionService
    retrieval_service: RetrievalService
    rag: GroundedRAG
    vector_store: QdrantVectorStore
    repository: InvoiceRepository
    client: OpenAI
    agent: AgentService | None = None
    conversation_store: ConversationStore | None = None


def _create_client(configuration: Settings) -> OpenAI:
    return OpenAI(
        base_url=configuration.llm_base_url,
        api_key=configuration.llm_api_key or "ollama",
    )


def create_invoice_pipeline(settings: Settings | None = None) -> InvoicePipeline:
    configuration = settings or get_settings()
    client = _create_client(configuration)
    repository = InvoiceRepository(configuration.database_path)

    return InvoicePipeline(
        client=client,
        model=configuration.llm_model,
        repository=repository,
        fallback_model=configuration.llm_fallback_model,
        max_retries=configuration.extraction_max_retries,
        retry_base_delay=configuration.extraction_retry_base_delay,
    )


def create_application_services(
    settings: Settings | None = None,
) -> ApplicationServices:
    configuration = settings or get_settings()

    client = _create_client(configuration)
    repository = InvoiceRepository(configuration.database_path)
    conversation_store = ConversationStore(configuration.database_path)

    invoice_pipeline = InvoicePipeline(
        client=client,
        model=configuration.llm_model,
        repository=repository,
        fallback_model=configuration.llm_fallback_model,
        max_retries=configuration.extraction_max_retries,
        retry_base_delay=configuration.extraction_retry_base_delay,
    )

    vector_store = QdrantVectorStore(
        path=configuration.qdrant_path,
        collection_name=configuration.qdrant_collection,
        dimensions=configuration.embedding_dimensions,
    )

    embedding_client = EmbeddingClient(
        client=client,
        model=configuration.embedding_model,
        dimensions=configuration.embedding_dimensions,
    )

    document_ingestion = DocumentIngestionService(
        chunker=DocumentChunker(),
        embedding_client=embedding_client,
        vector_store=vector_store,
    )

    semantic_retriever = SemanticRetriever(
        embedding_client=embedding_client,
        vector_store=vector_store,
    )

    retrieval_service = RetrievalService(
        semantic_retriever=semantic_retriever,
        vector_store=vector_store,
        reranker=CrossEncoderReranker(
            score_fn=(
                load_cross_encoder_scorer(configuration.reranker_model)
                if configuration.reranker_model
                else None
            ),
            base_weight=configuration.reranker_base_weight,
        ),
    )

    rag = GroundedRAG(
        client=client,
        model=configuration.llm_model,
        retrieval_service=retrieval_service,
    )

    return ApplicationServices(
        invoice_pipeline=invoice_pipeline,
        document_ingestion=document_ingestion,
        retrieval_service=retrieval_service,
        rag=rag,
        vector_store=vector_store,
        repository=repository,
        client=client,
        agent=AgentService(
            repository=repository,
            rag=rag,
            llm_client=client,
            model=configuration.llm_model,
        ),
        conversation_store=conversation_store,
    )
