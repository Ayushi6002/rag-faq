"""Guide loader for PDF files using PyMuPDF (text) and pdfplumber (tables)."""

import re
from dataclasses import dataclass
from pathlib import Path

import pdfplumber
import pymupdf

from rag_faqs.loaders.faq_loader import make_stable_chunk_id, parse_version_and_date
from rag_faqs.models import Chunk
from rag_faqs.products import get_product_for_file
from rag_faqs.tokenizer import count_tokens

FOOTER_RE = re.compile(r"^(?:.+\|\s*)?Page\s+\d+\s*$", re.IGNORECASE)
H1_RE = re.compile(r"^(\d+)\.\s+(.+)$")
H2_RE = re.compile(r"^(\d+\.\d+)\s+(.+)$")
NUMBERED_STEP_RE = re.compile(r"^\d+[\.\)]\s+")
WARNING_RE = re.compile(r"^(warning|caution|important|note)\s*:", re.IGNORECASE)

TARGET_TOKENS = 400
MAX_TOKENS = 450


@dataclass
class _PageElement:
    """A text block or table on a PDF page, ordered by vertical position."""

    y0: float
    page: int
    kind: str  # "text" or "table"
    content: str


def _boxes_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    """Return True if the center of text block `a` lies inside table `b`."""
    cx = (a[0] + a[2]) / 2.0
    cy = (a[1] + a[3]) / 2.0
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def _format_markdown_table(rows: list[list[str | None]]) -> tuple[str, list[str]]:
    """Format extracted table rows as a Markdown table, returning (full_md, row_lines)."""
    cleaned: list[list[str]] = []
    for row in rows:
        cells: list[str] = []
        for c in row:
            raw_c = (c or "").strip()
            if "http://" in raw_c or "https://" in raw_c:
                cells.append(raw_c.replace("\n", ""))
            else:
                cells.append(raw_c.replace("\n", " "))
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return "", []

    header = cleaned[0]
    sep = ["---"] * len(header)
    header_line = "| " + " | ".join(header) + " |"
    sep_line = "| " + " | ".join(sep) + " |"
    body_lines = ["| " + " | ".join(r) + " |" for r in cleaned[1:]]
    all_lines = [header_line, sep_line, *body_lines]
    return "\n".join(all_lines), all_lines


def _extract_version_and_date(first_page_blocks: list[str]) -> tuple[str | None, str]:
    """Extract (version, updated_date) from the top of page 1."""
    for block in first_page_blocks[:4]:
        flat = " ".join(block.split())
        if any(
            kw in flat.lower()
            for kw in ("version", "firmware", "effective", "updated", "api version")
        ):
            return parse_version_and_date(flat)
    return None, "unknown"


def _extract_page_elements(pdf_path: Path) -> tuple[str | None, str, list[_PageElement]]:
    """Extract ordered text blocks (excluding footers and tables) and tables."""
    pymupdf_doc = pymupdf.open(str(pdf_path))  # type: ignore[no-untyped-call]
    elements: list[_PageElement] = []
    first_page_texts: list[str] = []
    doc_title: str | None = None

    with pdfplumber.open(str(pdf_path)) as pp_doc:
        for page_idx, pp_page in enumerate(pp_doc.pages, start=1):
            fitz_page = pymupdf_doc[page_idx - 1]
            found_tables = pp_page.find_tables()
            table_bboxes: list[tuple[float, float, float, float]] = []
            for tbl in found_tables:
                bbox = (
                    float(tbl.bbox[0]),
                    float(tbl.bbox[1]),
                    float(tbl.bbox[2]),
                    float(tbl.bbox[3]),
                )
                table_bboxes.append(bbox)
                rows = tbl.extract()
                md, _ = _format_markdown_table(rows)
                if md:
                    elements.append(
                        _PageElement(y0=bbox[1], page=page_idx, kind="table", content=md)
                    )

            page_height = float(fitz_page.rect.height)
            for block in fitz_page.get_text("blocks"):  # type: ignore[no-untyped-call]
                x0, y0, x1, y1, raw_text, _, block_type = block
                if block_type != 0:
                    continue
                # Remove footer by position (bottom margin of every page, including page 1)
                if float(y0) >= page_height - 55.0:
                    continue
                lines = [
                    ln.strip()
                    for ln in str(raw_text).splitlines()
                    if ln.strip() and not FOOTER_RE.match(ln.strip())
                ]
                if not lines:
                    continue
                text = "\n".join(lines)
                if page_idx == 1:
                    first_page_texts.append(text)
                    if doc_title is None:
                        doc_title = lines[0]
                        continue
                    flat = " ".join(text.split()).lower()
                    if (
                        len(first_page_texts) == 2
                        and not H1_RE.match(lines[0])
                        and not H2_RE.match(lines[0])
                        and (
                            "|" in text
                            or flat.startswith(("updated", "effective", "version", "api version"))
                        )
                    ):
                        continue
                elif doc_title is not None and text == doc_title:
                    continue
                b_box = (float(x0), float(y0), float(x1), float(y1))
                if any(_boxes_overlap(b_box, tb) for tb in table_bboxes):
                    continue
                elements.append(
                    _PageElement(y0=float(y0), page=page_idx, kind="text", content=text)
                )

    pymupdf_doc.close()  # type: ignore[no-untyped-call]
    elements.sort(key=lambda e: (e.page, e.y0))
    version, updated_date = _extract_version_and_date(first_page_texts)
    return version, updated_date, elements


def _split_long_text(prefix: str, paragraphs: list[str]) -> list[str]:
    """Split paragraphs into chunks <= MAX_TOKENS, keeping steps and warnings together."""
    units: list[str] = []
    for para in paragraphs:
        if units and WARNING_RE.match(para) and NUMBERED_STEP_RE.match(units[-1]):
            units[-1] = f"{units[-1]}\n{para}"
        else:
            units.append(para)

    chunks: list[str] = []
    current: list[str] = []
    for unit in units:
        candidate_body = "\n\n".join([*current, unit]) if current else unit
        candidate = f"{prefix}\n\n{candidate_body}"
        if count_tokens(candidate) <= TARGET_TOKENS:
            current.append(unit)
            continue
        if current:
            chunks.append(f"{prefix}\n\n" + "\n\n".join(current))
            current = [unit]
        else:
            if count_tokens(candidate) <= MAX_TOKENS:
                chunks.append(candidate)
            else:
                words = unit.split()
                part: list[str] = []
                for w in words:
                    test = f"{prefix}\n\n" + " ".join([*part, w])
                    if count_tokens(test) <= TARGET_TOKENS:
                        part.append(w)
                    else:
                        if part:
                            chunks.append(f"{prefix}\n\n" + " ".join(part))
                        part = [w]
                if part:
                    chunks.append(f"{prefix}\n\n" + " ".join(part))
    if current:
        chunks.append(f"{prefix}\n\n" + "\n\n".join(current))
    return chunks


def _split_table_if_needed(prefix: str, table_md: str) -> list[str]:
    """Keep table whole if <= MAX_TOKENS; otherwise split by rows repeating header."""
    full = f"{prefix}\n\n{table_md}"
    if count_tokens(full) <= MAX_TOKENS:
        return [full]

    lines = table_md.splitlines()
    if len(lines) <= 2:
        return [full]
    header = "\n".join(lines[:2])
    out: list[str] = []
    cur_rows: list[str] = []
    for row in lines[2:]:
        candidate = f"{prefix}\n\n{header}\n" + "\n".join([*cur_rows, row])
        if count_tokens(candidate) <= MAX_TOKENS:
            cur_rows.append(row)
        else:
            if cur_rows:
                out.append(f"{prefix}\n\n{header}\n" + "\n".join(cur_rows))
            cur_rows = [row]
    if cur_rows:
        out.append(f"{prefix}\n\n{header}\n" + "\n".join(cur_rows))
    return out


def _make_guide_prefix(
    product: str, version: str | None, updated_date: str, section: str
) -> str:
    """Build a clean chunk prefix for guide chunks."""
    ver_part = f"Version: {version}" if version else f"Updated: {updated_date}"
    return f"[Product: {product} | {ver_part} | Section: {section}]"


def load_guide_file(path: Path) -> list[Chunk]:
    """Load and chunk a PDF user guide."""
    source_file = path.name
    product = get_product_for_file(source_file)
    version, updated_date, elements = _extract_page_elements(path)

    h1_title = "Overview"
    h2_title: str | None = None
    chunks: list[Chunk] = []

    def current_section() -> str:
        return f"{h1_title} > {h2_title}" if h2_title else h1_title

    pending_paras: list[str] = []
    pending_page: int = 1
    chunk_seq = 0

    def flush_text() -> None:
        nonlocal chunk_seq
        if not pending_paras:
            return
        sec = current_section()
        prefix = _make_guide_prefix(product, version, updated_date, sec)
        for text in _split_long_text(prefix, pending_paras):
            chunk_seq += 1
            chunks.append(
                Chunk(
                    chunk_id=make_stable_chunk_id(source_file, f"{sec}::{chunk_seq}"),
                    product=product,
                    doc_type="guide",
                    version=version,
                    updated_date=updated_date,
                    source_file=source_file,
                    section=sec,
                    page=pending_page,
                    text=text,
                    token_count=count_tokens(text),
                )
            )
        pending_paras.clear()

    for elem in elements:
        if elem.kind == "table":
            flush_text()
            sec = current_section()
            prefix = _make_guide_prefix(product, version, updated_date, sec)
            for tbl_text in _split_table_if_needed(prefix, elem.content):
                chunk_seq += 1
                chunks.append(
                    Chunk(
                        chunk_id=make_stable_chunk_id(source_file, f"{sec}::tbl::{chunk_seq}"),
                        product=product,
                        doc_type="guide",
                        version=version,
                        updated_date=updated_date,
                        source_file=source_file,
                        section=sec,
                        page=elem.page,
                        text=tbl_text,
                        token_count=count_tokens(tbl_text),
                    )
                )
            continue

        first_line = elem.content.splitlines()[0].strip()
        if H2_RE.match(first_line):
            flush_text()
            h2_title = first_line
            pending_page = elem.page
            rest = "\n".join(elem.content.splitlines()[1:]).strip()
            if rest:
                pending_paras.append(rest)
        elif H1_RE.match(first_line):
            flush_text()
            h1_title = first_line
            h2_title = None
            pending_page = elem.page
            rest = "\n".join(elem.content.splitlines()[1:]).strip()
            if rest:
                pending_paras.append(rest)
        else:
            if not pending_paras:
                pending_page = elem.page
            pending_paras.append(elem.content)

    flush_text()
    return chunks
