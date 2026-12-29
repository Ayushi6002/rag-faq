"""Hybrid retrieval over local Qdrant, BM25, RRF, and CrossEncoder reranking."""

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from rag_faqs.models import Chunk
from rag_faqs.products import FILENAME_TO_PRODUCT
from rag_faqs.retrieval.embeddings import get_embedder, get_reranker

RetrievalMode = Literal["bm25", "vector", "hybrid", "hybrid_rerank"]
COLLECTION_NAME = "rag_chunks"
TOKEN_RE = re.compile(r"[a-z0-9]+")

# Map product aliases (lowercase) to canonical product name
PRODUCT_ALIASES: dict[str, str] = {
    "cloudvault": "CloudVault",
    "greenfield": "Greenfield University",
    "greenfield university": "Greenfield University",
    "homehub": "HomeHub",
    "payflow": "PayFlow",
    "peopledesk": "PeopleDesk",
    "securelife": "SecureLife Insurance",
    "securelife insurance": "SecureLife Insurance",
    "shipit": "ShipIt",
    "skyline": "Skyline Airlines",
    "skyline airlines": "Skyline Airlines",
    "swiftcart": "SwiftCart",
    "urbanbank": "UrbanBank",
}


class RetrievedChunk(BaseModel):
    """A retrieved chunk with rank and score."""

    chunk: Chunk
    rank: int
    score: float


def detect_products_in_query(query: str) -> list[str]:
    """Return all canonical product names explicitly named in the query."""
    q_lower = query.lower()
    matches: list[tuple[int, str]] = []
    for alias in sorted(PRODUCT_ALIASES, key=len, reverse=True):
        m = re.search(rf"\b{re.escape(alias)}\b", q_lower)
        if m:
            prod = PRODUCT_ALIASES[alias]
            if not any(p == prod for _, p in matches):
                matches.append((m.start(), prod))
    matches.sort(key=lambda x: x[0])
    return [prod for _, prod in matches]


def detect_product_in_query(query: str) -> str | None:
    """Return the first canonical product name in the query, or None."""
    prods = detect_products_in_query(query)
    return prods[0] if prods else None


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class Retriever:
    """Manages Qdrant vector index and BM25 index with metadata filtering."""

    def __init__(
        self,
        chunks: list[Chunk],
        qdrant_path: Path | str | None = Path("data/qdrant"),
    ) -> None:
        self.chunks = chunks
        self.id_to_idx = {c.chunk_id: i for i, c in enumerate(chunks)}
        self.all_products = sorted(set(FILENAME_TO_PRODUCT.values()))

        # Build BM25
        tokenized = [_tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

        # Build or connect to Qdrant
        if qdrant_path is None:
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(path=str(qdrant_path))

        self._ensure_qdrant_indexed()

    def _ensure_qdrant_indexed(self) -> None:
        collections = [c.name for c in self.client.get_collections().collections]
        if COLLECTION_NAME in collections:
            info = self.client.get_collection(COLLECTION_NAME)
            if info.points_count == len(self.chunks):
                return
            self.client.delete_collection(COLLECTION_NAME)

        embedder = get_embedder()
        dim = embedder.get_sentence_embedding_dimension()
        assert dim is not None
        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=dim, distance=models.Distance.COSINE
            ),
        )
        vectors = embedder.encode(
            [c.text for c in self.chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        points = [
            models.PointStruct(
                id=idx,
                vector=vec.tolist(),
                payload=chunk.model_dump(),
            )
            for idx, (chunk, vec) in enumerate(zip(self.chunks, vectors, strict=True))
        ]
        self.client.upsert(collection_name=COLLECTION_NAME, points=points)

    def _bm25_search(
        self,
        query: str,
        top_k: int,
        products: list[str] | None,
        doc_type: str | None,
    ) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(_tokenize(query))
        candidates: list[tuple[int, float]] = []
        for idx, chunk in enumerate(self.chunks):
            if products and chunk.product not in products:
                continue
            if doc_type and chunk.doc_type != doc_type:
                continue
            candidates.append((idx, float(scores[idx])))
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]

    def _vector_search(
        self,
        query: str,
        top_k: int,
        products: list[str] | None,
        doc_type: str | None,
    ) -> list[tuple[int, float]]:
        must: list[models.Condition] = []
        if products:
            must.append(
                models.FieldCondition(
                    key="product", match=models.MatchAny(any=products)
                )
            )
        if doc_type:
            must.append(
                models.FieldCondition(
                    key="doc_type", match=models.MatchValue(value=doc_type)
                )
            )
        q_filter = models.Filter(must=must) if must else None

        embedder = get_embedder()
        q_vec = embedder.encode(
            query, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

        res = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=q_vec,
            query_filter=q_filter,
            limit=top_k,
        )
        return [(int(p.id), float(p.score)) for p in res.points]

    def search(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        product: str | None = None,
        products: list[str] | None = None,
        doc_type: str | None = None,
    ) -> list[RetrievedChunk]:
        """Search chunks using the specified retrieval mode and filters."""
        prod_filter = products if products is not None else ([product] if product else None)
        if mode == "bm25":
            hits = self._bm25_search(query, top_k, prod_filter, doc_type)
            return [
                RetrievedChunk(chunk=self.chunks[idx], rank=r, score=score)
                for r, (idx, score) in enumerate(hits, start=1)
            ]

        if mode == "vector":
            hits = self._vector_search(query, top_k, prod_filter, doc_type)
            return [
                RetrievedChunk(chunk=self.chunks[idx], rank=r, score=score)
                for r, (idx, score) in enumerate(hits, start=1)
            ]

        # Hybrid (RRF) or Hybrid + Rerank
        pool_k = max(top_k * 4, 20)
        bm25_hits = self._bm25_search(query, pool_k, prod_filter, doc_type)
        vec_hits = self._vector_search(query, pool_k, prod_filter, doc_type)

        rrf_scores: dict[int, float] = {}
        k_rrf = 60.0
        for rank, (idx, _) in enumerate(bm25_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k_rrf + rank)
        for rank, (idx, _) in enumerate(vec_hits, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k_rrf + rank)

        sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        if mode == "hybrid":
            return [
                RetrievedChunk(chunk=self.chunks[idx], rank=r, score=score)
                for r, (idx, score) in enumerate(sorted_rrf[:top_k], start=1)
            ]

        # hybrid_rerank
        rerank_pool = sorted_rrf[: max(top_k * 3, 15)]
        if not rerank_pool:
            return []
        reranker = get_reranker()
        pairs = [(query, self.chunks[idx].text) for idx, _ in rerank_pool]
        ce_scores = reranker.predict(pairs, show_progress_bar=False)
        reranked = sorted(
            zip([idx for idx, _ in rerank_pool], ce_scores, strict=True),
            key=lambda x: float(x[1]),
            reverse=True,
        )
        return [
            RetrievedChunk(chunk=self.chunks[idx], rank=r, score=float(score))
            for r, (idx, score) in enumerate(reranked[:top_k], start=1)
        ]
