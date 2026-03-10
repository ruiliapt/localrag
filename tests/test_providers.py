from localrag.providers.base import EmbeddingProvider, LLMProvider
from localrag.providers import create_embedding_provider, create_llm_provider
from localrag.config import Config

def test_base_classes_are_abstract():
    import pytest
    with pytest.raises(TypeError):
        EmbeddingProvider()
    with pytest.raises(TypeError):
        LLMProvider()

def test_create_embedding_provider():
    config = Config()
    config.embedding.provider = "openai"
    config.embedding.api_key = "test-key"
    provider = create_embedding_provider(config.embedding)
    assert isinstance(provider, EmbeddingProvider)

def test_create_llm_provider():
    config = Config()
    config.llm.provider = "openai"
    config.llm.api_key = "test-key"
    provider = create_llm_provider(config.llm)
    assert isinstance(provider, LLMProvider)

def test_create_ollama_providers():
    config = Config()
    config.embedding.provider = "ollama"
    config.embedding.model = "nomic-embed-text"
    provider = create_embedding_provider(config.embedding)
    assert isinstance(provider, EmbeddingProvider)

def test_create_openai_compat_provider():
    config = Config()
    config.embedding.provider = "openai_compat"
    config.embedding.base_url = "http://localhost:8000/v1"
    config.embedding.api_key = "test"
    provider = create_embedding_provider(config.embedding)
    assert isinstance(provider, EmbeddingProvider)
