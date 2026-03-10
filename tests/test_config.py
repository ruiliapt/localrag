import os
import tempfile
from localrag.config import Config

def test_load_default_config():
    config = Config()
    assert config.chunking.chunk_size == 500
    assert config.chunking.overlap == 50
    assert config.search.top_k == 5

def test_load_config_from_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("chunking:\n  chunk_size: 1000\n")
        f.flush()
        config = Config(config_path=f.name)
        assert config.chunking.chunk_size == 1000
        assert config.chunking.overlap == 50
    os.unlink(f.name)

def test_config_set_and_get():
    config = Config()
    config.set("chunking.chunk_size", 800)
    assert config.chunking.chunk_size == 800

def test_config_env_override():
    os.environ["LOCALRAG_LLM_API_KEY"] = "test-key-123"
    config = Config()
    assert config.llm.api_key == "test-key-123"
    del os.environ["LOCALRAG_LLM_API_KEY"]
