import tempfile
from localrag.storage.vectorstore import VectorStore

class FakeEmbedding:
    def embed(self, texts):
        return [[float(hash(t) % 100) / 100.0] * 384 for t in texts]

def test_add_and_query():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VectorStore(persist_dir=tmpdir, embedding_provider=FakeEmbedding())
        ids = store.add(texts=["hello world", "foo bar"], metadatas=[{"doc_id": 1}, {"doc_id": 1}])
        assert len(ids) == 2
        results = store.query("hello", top_k=1)
        assert len(results) == 1
        assert "id" in results[0]

def test_delete():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VectorStore(persist_dir=tmpdir, embedding_provider=FakeEmbedding())
        ids = store.add(texts=["hello", "world"], metadatas=[{"doc_id": 1}, {"doc_id": 1}])
        store.delete(ids)
        results = store.query("hello", top_k=5)
        assert len(results) == 0

def test_delete_by_doc_id():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VectorStore(persist_dir=tmpdir, embedding_provider=FakeEmbedding())
        store.add(texts=["a", "b"], metadatas=[{"doc_id": 1}, {"doc_id": 2}])
        store.delete_by_doc_id(1)
        results = store.query("a", top_k=5)
        assert all(r["metadata"]["doc_id"] == 2 for r in results)
