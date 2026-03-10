from localrag.core.rag import RAGEngine

class FakeLLM:
    def chat(self, messages, temperature=0.7):
        user_msg = [m for m in messages if m["role"] == "user"][-1]["content"]
        return f"Answer based on: {user_msg[:50]}"

    async def chat_stream(self, messages, temperature=0.7):
        yield "streamed "
        yield "answer"

def test_build_prompt():
    engine = RAGEngine(llm_provider=FakeLLM())
    chunks = [
        {"chunk": "Python is a language.", "score": 0.9, "document": None, "chunk_index": 0},
        {"chunk": "It supports OOP.", "score": 0.8, "document": None, "chunk_index": 1},
    ]
    messages = engine.build_prompt("What is Python?", chunks)
    assert len(messages) == 2
    assert "Python is a language" in messages[0]["content"]
    assert "What is Python?" in messages[1]["content"]

def test_ask():
    engine = RAGEngine(llm_provider=FakeLLM())
    chunks = [
        {"chunk": "Python is great.", "score": 0.9, "document": None, "chunk_index": 0},
    ]
    answer = engine.ask("Tell me about Python", chunks)
    assert "Answer based on" in answer
