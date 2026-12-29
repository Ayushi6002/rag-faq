"""Ingestion pipeline: load all FAQs and guides and write data/chunks/chunks.jsonl."""

from collections import Counter
from pathlib import Path
from statistics import median

from rag_faqs.loaders.faq_loader import load_faq_file
from rag_faqs.loaders.guide_loader import load_guide_file
from rag_faqs.models import Chunk


def ingest_all(
    raw_dir: Path = Path("data/raw"),
    out_path: Path = Path("data/chunks/chunks.jsonl"),
) -> list[Chunk]:
    """Load all FAQ .docx and guide .pdf files and write chunks.jsonl."""
    chunks: list[Chunk] = []

    for faq_path in sorted((raw_dir / "faqs").glob("*.docx")):
        chunks.extend(load_faq_file(faq_path))

    for guide_path in sorted((raw_dir / "guides").glob("*.pdf")):
        chunks.extend(load_guide_file(guide_path))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")

    return chunks


def main() -> None:
    """Run ingestion and print summary statistics."""
    chunks = ingest_all()
    counts = Counter(c.source_file for c in chunks)
    tokens = [c.token_count for c in chunks]
    faq_count = sum(1 for c in chunks if c.doc_type == "faq")
    guide_count = sum(1 for c in chunks if c.doc_type == "guide")

    print(f"Total chunks: {len(chunks)} (FAQs: {faq_count}, Guides: {guide_count})")
    print(f"Tokens: min={min(tokens)}, median={median(tokens)}, max={max(tokens)}")
    print("\nCounts & version/date per file:")
    seen_ver: dict[str, tuple[str | None, str]] = {}
    for c in chunks:
        seen_ver[c.source_file] = (c.version, c.updated_date)
    for fname in sorted(counts):
        ver, dt = seen_ver[fname]
        print(f"  {fname}: {counts[fname]} chunks | version={ver!r} | updated_date={dt!r}")


if __name__ == "__main__":
    main()
