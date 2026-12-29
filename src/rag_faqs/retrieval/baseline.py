"""Naive fixed-size chunking + vector-only baseline for comparison."""

from pathlib import Path

import pymupdf
from docx import Document
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from rag_faqs.products import get_product_for_file
from rag_faqs.retrieval.embeddings import get_embedder
from rag_faqs.tokenizer import get_tokenizer


class NaiveChunk(BaseModel):
    """A fixed-size naive chunk."""

    chunk_id: str
    source_file: str
    product: str
    text: str


def build_naive_chunks(
    raw_dir: Path = Path("data/raw"),
    chunk_tokens: int = 400,
    overlap_tokens: int = 50,
) -> list[NaiveChunk]:
    """Extract raw text from all files and split into fixed-size token windows."""
    tokenizer = get_tokenizer()
    chunks: list[NaiveChunk] = []

    def add_doc_text(source_file: str, full_text: str) -> None:
        product = get_product_for_file(source_file)
        ids = tokenizer.encode(full_text, add_special_tokens=False)
        step = max(1, chunk_tokens - overlap_tokens)
        for idx, start in enumerate(range(0, len(ids), step)):
            window = ids[start : start + chunk_tokens]
            if not window:
                continue
            text = str(tokenizer.decode(window, skip_special_tokens=True))
            chunks.append(
                NaiveChunk(
                    chunk_id=f"naive_{Path(source_file).stem}_{idx}",
                    source_file=source_file,
                    product=product,
                    text=text,
                )
            )

    for p in sorted((raw_dir / "faqs").glob("*.docx")):
        doc = Document(str(p))
        text = "\n".join(para.text.strip() for para in doc.paragraphs if para.text.strip())
        add_doc_text(p.name, text)

    for p in sorted((raw_dir / "guides").glob("*.pdf")):
        pdf = pymupdf.open(str(p))  # type: ignore[no-untyped-call]
        text = "\n".join(
            str(pdf[i].get_text("text"))  # type: ignore[no-untyped-call]
            for i in range(len(pdf))
        )
        pdf.close()  # type: ignore[no-untyped-call]
        add_doc_text(p.name, text)

    return chunks


class NaiveRetriever:
    """Vector-only retriever over fixed-size naive chunks."""

    def __init__(self, chunks: list[NaiveChunk]) -> None:
        self.chunks = chunks
        self.client = QdrantClient(":memory:")
        embedder = get_embedder()
        dim = embedder.get_sentence_embedding_dimension()
        assert dim is not None
        self.client.create_collection(
            collection_name="naive",
            vectors_config=models.VectorParams(
                size=dim, distance=models.Distance.COSINE
            ),
        )
        vectors = embedder.encode(
            [c.text for c in chunks], normalize_embeddings=True, show_progress_bar=False
        )
        points = [
            models.PointStruct(id=i, vector=v.tolist(), payload=c.model_dump())
            for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))
        ]
        self.client.upsert(collection_name="naive", points=points)

    def search(self, query: str, top_k: int = 5) -> list[tuple[NaiveChunk, float]]:
        embedder = get_embedder()
        q_vec = embedder.encode(
            query, normalize_embeddings=True, show_progress_bar=False
        ).tolist()
        res = self.client.query_points(
            collection_name="naive", query=q_vec, limit=top_k
        )
        return [(self.chunks[int(p.id)], float(p.score)) for p in res.points]
