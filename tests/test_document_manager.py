import tempfile
import os
from localrag.core.document import DocumentManager
from localrag.config import Config

class FakeEmbedding:
    def embed(self, texts):
        return [[0.1] * 384 for _ in texts]

def _make_manager(tmpdir):
    config = Config()
    config.storage.data_dir = tmpdir
    config.chunking.chunk_size = 50
    config.chunking.overlap = 10
    return DocumentManager(config, embedding_provider=FakeEmbedding())

def test_add_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = os.path.join(tmpdir, "test.md")
        with open(test_file, "w") as f:
            f.write("# Test\n\nHello world content here.")
        mgr = _make_manager(tmpdir)
        doc = mgr.add_file(test_file)
        assert doc.title == "Test"
        assert doc.chunk_count > 0

def test_add_directory():
    with tempfile.TemporaryDirectory() as tmpdir:
        # Use separate dirs for data storage and test files to avoid scanning ChromaDB files
        data_dir = os.path.join(tmpdir, "data")
        docs_dir = os.path.join(tmpdir, "docs")
        os.makedirs(docs_dir)
        for name in ["a.md", "b.txt"]:
            with open(os.path.join(docs_dir, name), "w") as f:
                f.write(f"Content of {name}")
        config = Config()
        config.storage.data_dir = data_dir
        config.chunking.chunk_size = 50
        config.chunking.overlap = 10
        mgr = DocumentManager(config, embedding_provider=FakeEmbedding())
        docs = mgr.add_directory(docs_dir)
        assert len(docs) == 2

def test_delete():
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = os.path.join(tmpdir, "test.md")
        with open(test_file, "w") as f:
            f.write("# Test\n\nContent.")
        mgr = _make_manager(tmpdir)
        doc = mgr.add_file(test_file)
        mgr.delete(doc.id)
        assert len(mgr.list()) == 0

def test_search():
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = os.path.join(tmpdir, "test.md")
        with open(test_file, "w") as f:
            f.write("# Python Guide\n\nPython is a programming language.")
        mgr = _make_manager(tmpdir)
        mgr.add_file(test_file)
        results = mgr.search("python")
        assert len(results) > 0
