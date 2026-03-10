from __future__ import annotations

import tiktoken


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50, model: str = "cl100k_base") -> list[str]:
    if not text.strip():
        return []

    try:
        enc = tiktoken.get_encoding(model)
    except Exception:
        enc = tiktoken.get_encoding("cl100k_base")

    tokens = enc.encode(text)

    if len(tokens) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text_str = enc.decode(chunk_tokens)
        chunks.append(chunk_text_str)
        if end >= len(tokens):
            break
        start = end - overlap

    return chunks
