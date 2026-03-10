from __future__ import annotations
from typing import AsyncIterator

from localrag.providers.base import LLMProvider

SYSTEM_PROMPT_TEMPLATE = """You are a helpful assistant that answers questions based on the provided knowledge base content.
Use the following context to answer the user's question. If the context doesn't contain enough information to answer, say so honestly.

Context:
{context}
"""


class RAGEngine:
    def __init__(self, llm_provider: LLMProvider):
        self.llm = llm_provider

    def build_prompt(self, question: str, chunks: list[dict]) -> list[dict]:
        context_parts = []
        for i, chunk in enumerate(chunks):
            doc = chunk.get("document")
            source = doc.title if doc else f"Chunk {i}"
            context_parts.append(f"[{source}] (relevance: {chunk['score']:.2f})\n{chunk['chunk']}")

        context = "\n\n---\n\n".join(context_parts)
        system_msg = SYSTEM_PROMPT_TEMPLATE.format(context=context)

        return [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": question},
        ]

    def ask(self, question: str, chunks: list[dict], temperature: float = 0.7) -> str:
        messages = self.build_prompt(question, chunks)
        return self.llm.chat(messages, temperature=temperature)

    async def ask_stream(self, question: str, chunks: list[dict],
                         temperature: float = 0.7) -> AsyncIterator[str]:
        messages = self.build_prompt(question, chunks)
        async for token in self.llm.chat_stream(messages, temperature=temperature):
            yield token
