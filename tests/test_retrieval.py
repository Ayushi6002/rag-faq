from pathlib import Path

from rag_faqs.ingest import ingest_all
from rag_faqs.retrieval.index import (
    Retriever,
    detect_product_in_query,
    detect_products_in_query,
)


def test_detect_product_in_query() -> None:
    assert detect_product_in_query("How much space does CloudVault give?") == "CloudVault"
    assert detect_product_in_query("What is the HomeHub factory reset?") == "HomeHub"
    assert detect_product_in_query("How do I reset it?") is None


def test_detect_products_in_query_zero_one_two() -> None:
    assert detect_products_in_query("How do I reset it?") == []
    assert detect_products_in_query("How much space does CloudVault give?") == ["CloudVault"]
    assert detect_products_in_query(
        "Compare CloudVault Free and HomeHub without a subscription."
    ) == ["CloudVault", "HomeHub"]


def test_product_filter_in_bm25_and_vector(tmp_path: Path) -> None:
    chunks = ingest_all(out_path=tmp_path / "chunks.jsonl")
    retriever = Retriever(chunks, qdrant_path=None)

    for mode in ("bm25", "vector", "hybrid", "hybrid_rerank"):
        results = retriever.search(
            "reset", mode=mode, top_k=5, product="HomeHub"
        )
        assert len(results) > 0
        assert all(r.chunk.product == "HomeHub" for r in results)

        faq_only = retriever.search(
            "storage", mode=mode, top_k=5, product="CloudVault", doc_type="faq"
        )
        assert len(faq_only) > 0
        assert all(
            r.chunk.product == "CloudVault" and r.chunk.doc_type == "faq"
            for r in faq_only
        )
