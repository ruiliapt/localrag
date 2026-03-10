import tempfile
import os
from unittest.mock import patch

# Set test data dir before importing app
_test_dir = tempfile.mkdtemp()
os.environ["LOCALRAG_STORAGE_DATA_DIR"] = _test_dir
os.environ["OPENAI_API_KEY"] = "test-fake-key"

from localrag.api import app, reset_state, get_manager as _get_manager

# Reset global state so the app picks up the test data dir
reset_state()

from fastapi.testclient import TestClient


class FakeEmbedding:
    def embed(self, texts):
        results = []
        for t in texts:
            vec = [0.0] * 384
            for i, ch in enumerate(t[:384]):
                vec[i] = ord(ch) / 1000.0
            results.append(vec)
        return results


# Patch create_embedding_provider to return FakeEmbedding
_original_get_manager = None


def _patched_get_manager():
    from localrag import api
    if api._manager is None:
        from localrag.core.document import DocumentManager
        config = api.get_config()
        api._manager = DocumentManager(config, embedding_provider=FakeEmbedding())
    return api._manager


# Apply the patch
import localrag.api as api_module
api_module.get_manager = _patched_get_manager
app.dependency_overrides = {}

client = TestClient(app)


def test_health():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_get_config():
    resp = client.get("/api/config")
    assert resp.status_code == 200
    assert "embedding" in resp.json()


def test_list_documents_empty():
    resp = client.get("/api/documents")
    assert resp.status_code == 200
    assert resp.json() == []
