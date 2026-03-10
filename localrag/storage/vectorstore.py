from __future__ import annotations
import uuid

import chromadb
from chromadb.config import Settings

from localrag.providers.base import EmbeddingProvider


class VectorStore:
    def __init__(self, persist_dir: str, embedding_provider: EmbeddingProvider,
                 collection_name: str = "localrag"):
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.embedding_provider = embedding_provider
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, texts: list[str], metadatas: list[dict]) -> list[str]:
        ids = [str(uuid.uuid4()) for _ in texts]
        embeddings = self.embedding_provider.embed(texts)
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        return ids

    def query(self, text: str, top_k: int = 5) -> list[dict]:
        embeddings = self.embedding_provider.embed([text])
        results = self.collection.query(
            query_embeddings=embeddings,
            n_results=top_k,
        )
        items = []
        if results["ids"] and results["ids"][0]:
            for i, id_ in enumerate(results["ids"][0]):
                items.append({
                    "id": id_,
                    "document": results["documents"][0][i] if results["documents"] else "",
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else 0,
                })
        return items

    def delete(self, ids: list[str]):
        if ids:
            self.collection.delete(ids=ids)

    def delete_by_doc_id(self, doc_id: int):
        self.collection.delete(where={"doc_id": doc_id})
