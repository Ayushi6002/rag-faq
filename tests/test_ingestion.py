import re
from pathlib import Path

import pdfplumber

from rag_faqs.ingest import ingest_all
from rag_faqs.models import Chunk

FOOTER_PATTERN = re.compile(r"(?:^.+\|\s*)?Page\s+\d+\s*$", re.IGNORECASE | re.MULTILINE)


def test_faq_pair_count_is_126(tmp_path: Path) -> None:
    chunks = ingest_all(out_path=tmp_path / "chunks.jsonl")
    faq_chunks = [c for c in chunks if c.doc_type == "faq"]
    assert len(faq_chunks) == 126
    for c in faq_chunks:
        assert c.text.startswith(f"[Product: {c.product} | FAQ | Category: {c.category}]")


def test_no_page_footer_in_any_chunk(tmp_path: Path) -> None:
    chunks = ingest_all(out_path=tmp_path / "chunks.jsonl")
    for chunk in chunks:
        assert not FOOTER_PATTERN.search(chunk.text), (
            f"Footer found in {chunk.chunk_id} ({chunk.source_file})"
        )


def test_no_chunk_exceeds_450_tokens(tmp_path: Path) -> None:
    chunks = ingest_all(out_path=tmp_path / "chunks.jsonl")
    for chunk in chunks:
        assert chunk.token_count <= 450, (
            f"Chunk {chunk.chunk_id} has {chunk.token_count} tokens (> 450)"
        )


def test_all_17_tables_integrity(tmp_path: Path) -> None:
    chunks = ingest_all(out_path=tmp_path / "chunks.jsonl")
    guide_chunks = [c for c in chunks if c.doc_type == "guide"]
    table_count = 0

    for pdf_path in sorted(Path("data/raw/guides").glob("*.pdf")):
        file_chunks = [c for c in guide_chunks if c.source_file == pdf_path.name]
        table_chunks = [c for c in file_chunks if "\n| ---" in c.text]
        loose_chunks = [c for c in file_chunks if "\n| ---" not in c.text]

        with pdfplumber.open(str(pdf_path)) as pp:
            for page in pp.pages:
                for tbl in page.find_tables():
                    table_count += 1
                    rows = tbl.extract()
                    cleaned = [
                        [
                            (cell or "").strip().replace("\n", "")
                            if ("http://" in (cell or "") or "https://" in (cell or ""))
                            else (cell or "").replace("\n", " ").strip()
                            for cell in row
                        ]
                        for row in rows
                        if any((cell or "").strip() for cell in row)
                    ]
                    header_cells = cleaned[0]
                    # Find matching table chunk containing the header row
                    matching = [
                        c
                        for c in table_chunks
                        if "| " + " | ".join(header_cells) + " |" in c.text
                    ]
                    assert len(matching) >= 1, (
                        f"Missing table header {header_cells} in {pdf_path.name}"
                    )
                    for body_row in cleaned[1:]:
                        row_md = "| " + " | ".join(body_row) + " |"
                        assert any(row_md in c.text for c in matching), (
                            f"Missing table row {row_md} in {pdf_path.name}"
                        )
                        # Ensure first cell + second cell don't appear together as loose text
                        if len(body_row) >= 2 and body_row[0] and body_row[1]:
                            for lc in loose_chunks:
                                assert not (
                                    body_row[0] in lc.text and body_row[1] in lc.text
                                ), f"Table row leaked as loose text in {lc.chunk_id}"

    assert table_count == 17


def test_chunk_ids_stable_across_runs(tmp_path: Path) -> None:
    chunks_run1: list[Chunk] = ingest_all(out_path=tmp_path / "run1.jsonl")
    chunks_run2: list[Chunk] = ingest_all(out_path=tmp_path / "run2.jsonl")
    ids1 = [c.chunk_id for c in chunks_run1]
    ids2 = [c.chunk_id for c in chunks_run2]
    assert ids1 == ids2


def _norm(text: str) -> str:
    return " ".join(text.replace("|", " ").replace("•", " ").lower().split())


def test_all_body_text_covered(tmp_path: Path) -> None:
    import pymupdf
    from docx import Document

    chunks = ingest_all(out_path=tmp_path / "chunks.jsonl")
    by_file: dict[str, str] = {}
    for c in chunks:
        by_file[c.source_file] = by_file.get(c.source_file, "") + " " + _norm(c.text)

    # Check all 10 Word files
    for docx_path in sorted(Path("data/raw/faqs").glob("*.docx")):
        doc = Document(str(docx_path))
        joined = by_file[docx_path.name]
        in_qa = False
        for p in doc.paragraphs:
            t = p.text.strip()
            if not t:
                continue
            style = p.style.name if p.style else ""
            if style == "Heading 2":
                in_qa = True
                assert _norm(t) in joined, f"Missing H2 {t!r} in {docx_path.name}"
            elif style != "Heading 1" and in_qa:
                assert _norm(t) in joined, f"Missing FAQ body {t!r} in {docx_path.name}"

    # Check all 5 PDFs
    for pdf_path in sorted(Path("data/raw/guides").glob("*.pdf")):
        joined = by_file[pdf_path.name]
        pdf = pymupdf.open(str(pdf_path))  # type: ignore[no-untyped-call]
        doc_title: str | None = None
        for page_idx in range(len(pdf)):
            page = pdf[page_idx]
            h = float(page.rect.height)
            for block in page.get_text("blocks"):  # type: ignore[no-untyped-call]
                _, y0, _, _, raw, _, btype = block
                if btype != 0 or float(y0) >= h - 55.0:
                    continue
                lines = [ln.strip() for ln in str(raw).splitlines() if ln.strip()]
                if not lines:
                    continue
                text = "\n".join(lines)
                if page_idx == 0 and doc_title is None:
                    doc_title = lines[0]
                    continue
                if text == doc_title:
                    continue
                if page_idx == 0 and "|" in text and any(
                    k in text.lower() for k in ("updated", "effective", "version")
                ):
                    continue
                for ln in lines:
                    norm_ln = _norm(ln)
                    no_sp = norm_ln.replace(" ", "") in joined.replace(" ", "")
                    assert norm_ln in joined or no_sp, (
                        f"Missing PDF line {ln!r} in {pdf_path.name} p{page_idx + 1}"
                    )
        pdf.close()  # type: ignore[no-untyped-call]
