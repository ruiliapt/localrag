import tempfile
import os
from localrag.config import Config
from localrag.core.document import DocumentManager
from localrag.core.search import SearchEngine
from localrag.core.rag import RAGEngine

class FakeEmbedding:
    def embed(self, texts):
        results = []
        for t in texts:
            vec = [0.0] * 384
            for i, ch in enumerate(t[:384]):
                vec[i] = ord(ch) / 1000.0
            results.append(vec)
        return results

class FakeLLM:
    def chat(self, messages, temperature=0.7):
        return "This is a test answer based on the context."

    async def chat_stream(self, messages, temperature=0.7):
        yield "Test "
        yield "answer."

def test_full_pipeline():
    with tempfile.TemporaryDirectory() as tmpdir:
        config = Config()
        config.storage.data_dir = tmpdir
        config.chunking.chunk_size = 100

        embedding = FakeEmbedding()
        mgr = DocumentManager(config, embedding_provider=embedding)

        f1 = os.path.join(tmpdir, "python.md")
        with open(f1, "w") as f:
            f.write("# Python Guide\n\nPython is a versatile programming language.\nIt supports multiple paradigms.")

        f2 = os.path.join(tmpdir, "rust.md")
        with open(f2, "w") as f:
            f.write("# Rust Guide\n\nRust is a systems programming language.\nIt focuses on safety and performance.")

        doc1 = mgr.add_file(f1, tags=["programming", "python"])
        doc2 = mgr.add_file(f2, tags=["programming", "rust"])
        assert doc1.chunk_count > 0
        assert doc2.chunk_count > 0

        docs = mgr.list()
        assert len(docs) == 2

        python_docs = mgr.list(tag="python")
        assert len(python_docs) == 1

        engine = SearchEngine(mgr)
        results = engine.search("python programming")
        assert len(results) > 0

        rag = RAGEngine(FakeLLM())
        answer = rag.ask("What is Python?", results)
        assert len(answer) > 0

        mgr.delete(doc1.id)
        assert len(mgr.list()) == 1
