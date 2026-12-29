"""Local CPU embedding and cross-encoder reranking models."""

from functools import lru_cache

from sentence_transformers import CrossEncoder, SentenceTransformer

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """Load and cache BAAI/bge-base-en-v1.5 on CPU."""
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """Load and cache cross-encoder/ms-marco-MiniLM-L-6-v2 on CPU."""
    return CrossEncoder(RERANKER_MODEL, device="cpu")  # type: ignore[no-any-return]
