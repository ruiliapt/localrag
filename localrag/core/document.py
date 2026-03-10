from __future__ import annotations
import os
from pathlib import Path

from localrag.config import Config
from localrag.core.parser import parse_file, parse_url
from localrag.core.chunker import chunk_text
from localrag.models import Document
from localrag.providers.base import EmbeddingProvider
from localrag.storage.database import Database
from localrag.storage.vectorstore import VectorStore


class DocumentManager:
    def __init__(self, config: Config, embedding_provider: EmbeddingProvider):
        data_dir = Path(config.storage.data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.db = Database(str(data_dir / "localrag.db"))
        self.vectorstore = VectorStore(
            persist_dir=str(data_dir / "chroma"),
            embedding_provider=embedding_provider,
        )

    def add_file(self, file_path: str, tags: list[str] | None = None) -> Document:
        result = parse_file(file_path)
        return self._ingest(result.title, result.file_path, result.file_type,
                            result.content, tags or [])

    def add_url(self, url: str, tags: list[str] | None = None) -> Document:
        result = parse_url(url)
        return self._ingest(result.title, result.file_path, result.file_type,
                            result.content, tags or [])

    def add_directory(self, dir_path: str, tags: list[str] | None = None) -> list[Document]:
        docs = []
        for root, _, files in os.walk(dir_path):
            for fname in sorted(files):
                fpath = os.path.join(root, fname)
                try:
                    doc = self.add_file(fpath, tags)
                    if doc.chunk_count > 0:
                        docs.append(doc)
                except Exception:
                    continue
        return docs

    def _ingest(self, title: str, file_path: str, file_type: str,
                content: str, tags: list[str]) -> Document:
        if not content.strip():
            return Document(title=title, file_path=file_path, file_type=file_type,
                            content="", tags=tags, chunk_count=0)

        chunks = chunk_text(content, self.config.chunking.chunk_size, self.config.chunking.overlap)
        doc = self.db.add_document(
            title=title, file_path=file_path, file_type=file_type,
            content=content, tags=tags, chunk_count=len(chunks),
        )

        chromadb_ids = self.vectorstore.add(
            texts=chunks,
            metadatas=[{"doc_id": doc.id, "chunk_index": i} for i in range(len(chunks))],
        )

        for i, (chunk, cid) in enumerate(zip(chunks, chromadb_ids)):
            self.db.add_chunk(document_id=doc.id, chunk_index=i, content=chunk, chromadb_id=cid)

        return doc

    def list(self, tag: str | None = None) -> list[Document]:
        return self.db.list_documents(tag=tag)

    def delete(self, doc_id: int):
        self.vectorstore.delete_by_doc_id(doc_id)
        self.db.delete_document(doc_id)

    def update_tags(self, doc_id: int, tags: list[str]):
        self.db.update_tags(doc_id, tags)

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        k = top_k or self.config.search.top_k
        results = self.vectorstore.query(query, top_k=k)
        enriched = []
        for r in results:
            doc = self.db.get_document(r["metadata"].get("doc_id"))
            enriched.append({
                "chunk": r["document"],
                "score": 1 - r["distance"],
                "document": doc,
                "chunk_index": r["metadata"].get("chunk_index", 0),
            })
        return enriched
