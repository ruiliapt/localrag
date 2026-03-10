from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path

import sqlalchemy as sa
from sqlalchemy import create_engine, MetaData, Table, Column, Integer, String, Text, DateTime

from localrag.models import Document, Chunk

metadata = MetaData()

documents_table = Table(
    "documents", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("title", String, nullable=False),
    Column("file_path", String, nullable=False),
    Column("file_type", String, nullable=False),
    Column("content", Text, nullable=False),
    Column("tags", Text, nullable=False, default="[]"),
    Column("chunk_count", Integer, nullable=False, default=0),
    Column("created_at", DateTime, default=datetime.utcnow),
    Column("updated_at", DateTime, default=datetime.utcnow, onupdate=datetime.utcnow),
)

chunks_table = Table(
    "chunks", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("document_id", Integer, sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
    Column("chunk_index", Integer, nullable=False),
    Column("content", Text, nullable=False),
    Column("chromadb_id", String, nullable=False),
)


class Database:
    def __init__(self, db_path: str):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{db_path}", echo=False)
        metadata.create_all(self.engine)

    def add_document(self, title: str, file_path: str, file_type: str,
                     content: str, tags: list[str], chunk_count: int) -> Document:
        now = datetime.utcnow()
        with self.engine.connect() as conn:
            result = conn.execute(
                documents_table.insert().values(
                    title=title, file_path=file_path, file_type=file_type,
                    content=content, tags=json.dumps(tags), chunk_count=chunk_count,
                    created_at=now, updated_at=now,
                )
            )
            conn.commit()
            doc_id = result.inserted_primary_key[0]
        return Document(id=doc_id, title=title, file_path=file_path, file_type=file_type,
                        content=content, tags=tags, chunk_count=chunk_count,
                        created_at=now, updated_at=now)

    def list_documents(self, tag: str | None = None) -> list[Document]:
        with self.engine.connect() as conn:
            query = sa.select(documents_table)
            rows = conn.execute(query).fetchall()
        docs = []
        for row in rows:
            doc = Document(
                id=row.id, title=row.title, file_path=row.file_path,
                file_type=row.file_type, content=row.content,
                tags=json.loads(row.tags), chunk_count=row.chunk_count,
                created_at=row.created_at, updated_at=row.updated_at,
            )
            if tag and tag not in doc.tags:
                continue
            docs.append(doc)
        return docs

    def get_document(self, doc_id: int) -> Document | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                sa.select(documents_table).where(documents_table.c.id == doc_id)
            ).fetchone()
        if not row:
            return None
        return Document(
            id=row.id, title=row.title, file_path=row.file_path,
            file_type=row.file_type, content=row.content,
            tags=json.loads(row.tags), chunk_count=row.chunk_count,
            created_at=row.created_at, updated_at=row.updated_at,
        )

    def update_tags(self, doc_id: int, tags: list[str]):
        with self.engine.connect() as conn:
            conn.execute(
                documents_table.update().where(documents_table.c.id == doc_id).values(
                    tags=json.dumps(tags), updated_at=datetime.utcnow()
                )
            )
            conn.commit()

    def delete_document(self, doc_id: int):
        with self.engine.connect() as conn:
            conn.execute(chunks_table.delete().where(chunks_table.c.document_id == doc_id))
            conn.execute(documents_table.delete().where(documents_table.c.id == doc_id))
            conn.commit()

    def add_chunk(self, document_id: int, chunk_index: int, content: str, chromadb_id: str) -> Chunk:
        with self.engine.connect() as conn:
            result = conn.execute(
                chunks_table.insert().values(
                    document_id=document_id, chunk_index=chunk_index,
                    content=content, chromadb_id=chromadb_id,
                )
            )
            conn.commit()
            chunk_id = result.inserted_primary_key[0]
        return Chunk(id=chunk_id, document_id=document_id, chunk_index=chunk_index,
                     content=content, chromadb_id=chromadb_id)

    def get_chunks(self, document_id: int) -> list[Chunk]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                sa.select(chunks_table)
                .where(chunks_table.c.document_id == document_id)
                .order_by(chunks_table.c.chunk_index)
            ).fetchall()
        return [
            Chunk(id=r.id, document_id=r.document_id, chunk_index=r.chunk_index,
                  content=r.content, chromadb_id=r.chromadb_id)
            for r in rows
        ]

    def get_chunks_by_chromadb_ids(self, chromadb_ids: list[str]) -> list[Chunk]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                sa.select(chunks_table).where(chunks_table.c.chromadb_id.in_(chromadb_ids))
            ).fetchall()
        return [
            Chunk(id=r.id, document_id=r.document_id, chunk_index=r.chunk_index,
                  content=r.content, chromadb_id=r.chromadb_id)
            for r in rows
        ]
