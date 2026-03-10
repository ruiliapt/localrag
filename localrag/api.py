from __future__ import annotations
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from localrag.config import Config
from localrag.core.document import DocumentManager
from localrag.core.search import SearchEngine
from localrag.core.rag import RAGEngine
from localrag.providers import create_embedding_provider, create_llm_provider

app = FastAPI(title="LocalRAG", version="0.1.0")

_config: Config | None = None
_manager: DocumentManager | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config()
    return _config


def get_manager() -> DocumentManager:
    global _manager
    if _manager is None:
        config = get_config()
        embedding = create_embedding_provider(config.embedding)
        _manager = DocumentManager(config, embedding_provider=embedding)
    return _manager


def reset_state():
    """Reset global state (useful for testing)."""
    global _config, _manager
    _config = None
    _manager = None


class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

class AskRequest(BaseModel):
    question: str
    top_k: int = 5

class ConfigUpdate(BaseModel):
    key: str
    value: str


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/config")
def get_config_route():
    cfg = get_config()
    return {
        "embedding": {"provider": cfg.embedding.provider, "model": cfg.embedding.model},
        "llm": {"provider": cfg.llm.provider, "model": cfg.llm.model},
        "chunking": {"chunk_size": cfg.chunking.chunk_size, "overlap": cfg.chunking.overlap},
        "search": {"top_k": cfg.search.top_k},
        "storage": {"data_dir": cfg.storage.data_dir},
    }


@app.put("/api/config")
def update_config(req: ConfigUpdate):
    cfg = get_config()
    try:
        cfg.set(req.key, req.value)
        cfg.save()
    except (KeyError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "ok", "key": req.key, "value": req.value}


@app.get("/api/documents")
def list_documents(tag: Optional[str] = None):
    mgr = get_manager()
    docs = mgr.list(tag=tag)
    return [
        {
            "id": d.id, "title": d.title, "file_path": d.file_path,
            "file_type": d.file_type, "tags": d.tags, "chunk_count": d.chunk_count,
            "created_at": str(d.created_at) if d.created_at else None,
        }
        for d in docs
    ]


@app.post("/api/documents")
async def add_document(
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    tags: Optional[str] = Form(None),
):
    mgr = get_manager()
    tag_list = [t.strip() for t in tags.split(",")] if tags else []

    if url:
        doc = mgr.add_url(url, tags=tag_list)
    elif file:
        import tempfile as tf
        import os
        tmp = tf.NamedTemporaryFile(delete=False, suffix=f"_{file.filename}")
        content = await file.read()
        tmp.write(content)
        tmp.close()
        try:
            doc = mgr.add_file(tmp.name, tags=tag_list)
        finally:
            os.unlink(tmp.name)
    else:
        raise HTTPException(status_code=400, detail="Provide either file or url")

    return {"id": doc.id, "title": doc.title, "chunk_count": doc.chunk_count}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int):
    mgr = get_manager()
    doc = mgr.db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    mgr.delete(doc_id)
    return {"status": "deleted", "id": doc_id}


@app.post("/api/search")
def search_documents(req: SearchRequest):
    mgr = get_manager()
    engine = SearchEngine(mgr)
    results = engine.search(req.query, top_k=req.top_k)
    return [
        {
            "chunk": r["chunk"],
            "score": r["score"],
            "keyword_match": r.get("keyword_match", False),
            "document": {
                "id": r["document"].id,
                "title": r["document"].title,
            } if r["document"] else None,
        }
        for r in results
    ]


@app.post("/api/ask")
async def ask_question(req: AskRequest):
    config = get_config()
    mgr = get_manager()
    search_engine = SearchEngine(mgr)
    llm = create_llm_provider(config.llm)
    rag = RAGEngine(llm)

    results = search_engine.search(req.question, top_k=req.top_k)
    if not results:
        return {"answer": "No relevant documents found.", "sources": []}

    async def stream():
        async for token in rag.ask_stream(req.question, results):
            yield token

    return StreamingResponse(stream(), media_type="text/plain")
