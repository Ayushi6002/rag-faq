"""FastAPI application for the cited RAG assistant."""

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag_faqs.eval_retrieval import load_chunks
from rag_faqs.llm import OllamaProvider, Settings
from rag_faqs.products import FILENAME_TO_PRODUCT
from rag_faqs.qa import QAResponse, answer_question
from rag_faqs.retrieval.index import RetrievalMode, Retriever

app = FastAPI(title="Cited RAG Assistant")


class AskRequest(BaseModel):
    """Request body for /api/ask."""

    question: str = Field(min_length=1)
    product: str | None = None
    doc_type: str | None = None
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    chunks = load_chunks(Path("data/chunks/chunks.jsonl"))
    return Retriever(chunks, qdrant_path=Path("data/qdrant"))


@lru_cache(maxsize=1)
def get_llm() -> OllamaProvider:
    settings = Settings()
    return OllamaProvider(
        base_url=settings.ollama_base_url,
        api_key=settings.ollama_api_key,
    )


STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


@app.get("/")
def index() -> FileResponse:
    """Serve the single-page UI."""
    return FileResponse(STATIC_INDEX)


@app.get("/api/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/api/filters")
def filters() -> dict[str, list[str]]:
    """Return available products and doc types."""
    return {
        "products": sorted(set(FILENAME_TO_PRODUCT.values())),
        "doc_types": ["faq", "guide"],
        "modes": ["bm25", "vector", "hybrid", "hybrid_rerank"],
    }


@app.post("/api/ask", response_model=QAResponse)
def ask(req: AskRequest) -> QAResponse:
    """Answer a question using retrieved chunks and the configured LLM."""
    return answer_question(
        question=req.question,
        retriever=get_retriever(),
        llm=get_llm(),
        mode=req.mode,
        top_k=req.top_k,
        product_filter=req.product or None,
        doc_type_filter=req.doc_type or None,
    )
