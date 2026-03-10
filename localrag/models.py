from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class Document:
    id: Optional[int] = None
    title: str = ""
    file_path: str = ""
    file_type: str = ""
    content: str = ""
    tags: list[str] = field(default_factory=list)
    chunk_count: int = 0
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


@dataclass
class Chunk:
    id: Optional[int] = None
    document_id: int = 0
    chunk_index: int = 0
    content: str = ""
    chromadb_id: str = ""
