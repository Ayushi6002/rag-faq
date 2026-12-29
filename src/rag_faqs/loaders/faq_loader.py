"""FAQ loader for .docx files using python-docx."""

import hashlib
import re
from pathlib import Path

from docx import Document

from rag_faqs.models import Chunk
from rag_faqs.products import get_product_for_file
from rag_faqs.tokenizer import count_tokens

FAQ_HEADING_RE = re.compile(r"^([A-Z]+-\d+)\s*:\s*(.+)$")
VERSION_RE = re.compile(
    r"(?:api\s+version\s*:?\s*|version\s*:?\s*|firmware\s*:?\s*|api\s+)(v?\d+(?:\.\d+)*)",
    re.IGNORECASE,
)
DATE_RE = re.compile(
    r"(?:updated|effective)\s*:?\s*(.+)$",
    re.IGNORECASE,
)


def parse_version_and_date(header_line: str) -> tuple[str | None, str]:
    """Split a document header line into (version, updated_date)."""
    version: str | None = None
    updated_date = "unknown"

    for part in [p.strip() for p in header_line.split("|")]:
        v_match = VERSION_RE.search(part)
        if v_match and version is None:
            version = v_match.group(1)
            continue
        d_match = DATE_RE.search(part)
        if d_match:
            updated_date = d_match.group(1).strip()
            continue

    if updated_date == "unknown":
        # Fallback for lines like "Version 4.0 | December 2026"
        parts = [p.strip() for p in header_line.split("|")]
        if len(parts) >= 2:
            updated_date = parts[-1]
        elif parts:
            updated_date = parts[0]

    return version, updated_date


def make_stable_chunk_id(source_file: str, key: str) -> str:
    """Create a deterministic chunk ID from source filename and a unique key."""
    digest = hashlib.sha256(f"{source_file}::{key}".encode()).hexdigest()[:12]
    stem = Path(source_file).stem
    return f"{stem}_{digest}"


def _extract_version_and_date(paragraphs: list[str]) -> tuple[str | None, str]:
    """Extract version and updated_date from the top of an FAQ document."""
    for text in paragraphs[:4]:
        if any(
            kw in text.lower()
            for kw in ("version", "updated", "effective", "academic year", "covers")
        ):
            return parse_version_and_date(text)
    return None, "unknown"


def load_faq_file(path: Path) -> list[Chunk]:
    """Load one .docx FAQ file into one Chunk per Q&A pair."""
    doc = Document(str(path))
    source_file = path.name
    product = get_product_for_file(source_file)

    non_empty = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    version, updated_date = _extract_version_and_date(non_empty)

    chunks: list[Chunk] = []
    current_category = "General"
    current_faq_id: str | None = None
    current_question: str | None = None
    answer_parts: list[str] = []

    def flush_pair() -> None:
        if current_faq_id is None or current_question is None:
            return
        answer = "\n".join(answer_parts).strip()
        prefix = f"[Product: {product} | FAQ | Category: {current_category}]"
        text = f"{prefix}\n{current_faq_id}: {current_question}\n{answer}"
        chunks.append(
            Chunk(
                chunk_id=make_stable_chunk_id(source_file, current_faq_id),
                product=product,
                doc_type="faq",
                version=version,
                updated_date=updated_date,
                source_file=source_file,
                section=current_category,
                page=None,
                text=text,
                faq_id=current_faq_id,
                category=current_category,
                token_count=count_tokens(text),
            )
        )

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = para.style.name if para.style else ""

        if style_name == "Heading 1":
            flush_pair()
            current_faq_id = None
            current_question = None
            answer_parts = []
            current_category = text
        elif style_name == "Heading 2":
            flush_pair()
            match = FAQ_HEADING_RE.match(text)
            if not match:
                raise ValueError(f"Invalid FAQ Heading 2 in {source_file}: {text!r}")
            current_faq_id = match.group(1)
            current_question = match.group(2).strip()
            answer_parts = []
        else:
            if current_faq_id is not None:
                answer_parts.append(text)

    flush_pair()
    return chunks
