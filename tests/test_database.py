import tempfile
import os
from localrag.storage.database import Database
from localrag.models import Document, Chunk

def test_create_document():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(os.path.join(tmpdir, "test.db"))
        doc = db.add_document(
            title="Test Doc",
            file_path="/tmp/test.md",
            file_type="md",
            content="Hello world",
            tags=["test", "demo"],
            chunk_count=1,
        )
        assert doc.id is not None
        assert doc.title == "Test Doc"
        assert doc.tags == ["test", "demo"]

def test_list_documents():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(os.path.join(tmpdir, "test.db"))
        db.add_document(title="A", file_path="/a", file_type="md", content="a", tags=[], chunk_count=0)
        db.add_document(title="B", file_path="/b", file_type="txt", content="b", tags=["x"], chunk_count=0)
        docs = db.list_documents()
        assert len(docs) == 2

def test_list_documents_by_tag():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(os.path.join(tmpdir, "test.db"))
        db.add_document(title="A", file_path="/a", file_type="md", content="a", tags=["python"], chunk_count=0)
        db.add_document(title="B", file_path="/b", file_type="txt", content="b", tags=["rust"], chunk_count=0)
        docs = db.list_documents(tag="python")
        assert len(docs) == 1
        assert docs[0].title == "A"

def test_delete_document():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(os.path.join(tmpdir, "test.db"))
        doc = db.add_document(title="A", file_path="/a", file_type="md", content="a", tags=[], chunk_count=0)
        db.delete_document(doc.id)
        assert len(db.list_documents()) == 0

def test_add_and_get_chunks():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(os.path.join(tmpdir, "test.db"))
        doc = db.add_document(title="A", file_path="/a", file_type="md", content="a", tags=[], chunk_count=2)
        db.add_chunk(document_id=doc.id, chunk_index=0, content="chunk 0", chromadb_id="c0")
        db.add_chunk(document_id=doc.id, chunk_index=1, content="chunk 1", chromadb_id="c1")
        chunks = db.get_chunks(doc.id)
        assert len(chunks) == 2
        assert chunks[0].content == "chunk 0"
