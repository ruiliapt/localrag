from __future__ import annotations
from localrag.providers.base import EmbeddingProvider, LLMProvider


def create_embedding_provider(config) -> EmbeddingProvider:
    if config.provider == "ollama":
        from localrag.providers.ollama import OllamaEmbedding
        return OllamaEmbedding(
            model=config.model,
            base_url=config.base_url or "http://localhost:11434",
        )
    elif config.provider == "openai_compat":
        from localrag.providers.openai_compat import OpenAICompatEmbedding
        return OpenAICompatEmbedding(
            model=config.model,
            base_url=config.base_url,
            api_key=config.api_key or "not-needed",
        )
    else:
        from localrag.providers.openai_provider import OpenAIEmbedding
        return OpenAIEmbedding(
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
        )


def create_llm_provider(config) -> LLMProvider:
    if config.provider == "ollama":
        from localrag.providers.ollama import OllamaLLM
        return OllamaLLM(
            model=config.model,
            base_url=config.base_url or "http://localhost:11434",
        )
    elif config.provider == "openai_compat":
        from localrag.providers.openai_compat import OpenAICompatLLM
        return OpenAICompatLLM(
            model=config.model,
            base_url=config.base_url,
            api_key=config.api_key or "not-needed",
        )
    else:
        from localrag.providers.openai_provider import OpenAILLM
        return OpenAILLM(
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
        )
