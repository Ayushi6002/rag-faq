"""Data models for chunks and retrieval."""

from typing import Literal

from pydantic import BaseModel


class Chunk(BaseModel):
    """A single indexed chunk from a user guide or FAQ."""

    chunk_id: str
    product: str
    doc_type: Literal["faq", "guide"]
    version: str | None = None
    updated_date: str
    source_file: str
    section: str
    page: int | None = None
    text: str
    faq_id: str | None = None
    category: str | None = None
    token_count: int
