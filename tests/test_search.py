import tempfile
import os
from localrag.core.document import DocumentManager
from localrag.core.search import SearchEngine
from localrag.config import Config

class FakeEmbedding:
    def embed(self, texts):
        results = []
        for t in texts:
            if "python" in t.lower():
                results.append([1.0] * 384)
            else:
                results.append([0.0] * 384)
        return results

def test_hybrid_search():
    with tempfile.TemporaryDirectory() as tmpdir:
        config = Config()
        config.storage.data_dir = tmpdir
        config.chunking.chunk_size = 50
        mgr = DocumentManager(config, embedding_provider=FakeEmbedding())

        f1 = os.path.join(tmpdir, "python.md")
        with open(f1, "w") as f:
            f.write("# Python\n\nPython is a programming language.")
        mgr.add_file(f1)

        engine = SearchEngine(mgr)
        results = engine.search("python")
        assert len(results) > 0
