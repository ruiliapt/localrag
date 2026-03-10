from __future__ import annotations
from localrag.core.document import DocumentManager


class SearchEngine:
    def __init__(self, doc_manager: DocumentManager):
        self.doc_manager = doc_manager

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        k = top_k or self.doc_manager.config.search.top_k

        semantic_results = self.doc_manager.search(query, top_k=k)

        keyword_doc_ids = set()
        all_docs = self.doc_manager.db.list_documents()
        query_lower = query.lower()
        for doc in all_docs:
            if query_lower in doc.content.lower() or query_lower in doc.title.lower():
                keyword_doc_ids.add(doc.id)

        for result in semantic_results:
            doc = result.get("document")
            if doc and doc.id in keyword_doc_ids:
                result["score"] = min(result["score"] * 1.2, 1.0)
                result["keyword_match"] = True
            else:
                result["keyword_match"] = False

        semantic_results.sort(key=lambda x: x["score"], reverse=True)
        return semantic_results[:k]
