from localrag.providers.openai_provider import OpenAIEmbedding, OpenAILLM


class OpenAICompatEmbedding(OpenAIEmbedding):
    def __init__(self, model: str, base_url: str, api_key: str = "not-needed"):
        super().__init__(model=model, api_key=api_key, base_url=base_url)


class OpenAICompatLLM(OpenAILLM):
    def __init__(self, model: str, base_url: str, api_key: str = "not-needed"):
        super().__init__(model=model, api_key=api_key, base_url=base_url)
