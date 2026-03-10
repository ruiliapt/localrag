from localrag.core.chunker import chunk_text

def test_short_text_single_chunk():
    chunks = chunk_text("Hello world", chunk_size=500, overlap=50)
    assert len(chunks) == 1
    assert chunks[0] == "Hello world"

def test_long_text_multiple_chunks():
    paragraphs = [f"Paragraph {i}. " + "word " * 50 for i in range(10)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    for i in range(len(chunks) - 1):
        assert chunks[i] != chunks[i + 1]

def test_empty_text():
    chunks = chunk_text("", chunk_size=500, overlap=50)
    assert chunks == []

def test_respects_chunk_size():
    text = "word " * 1000
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    for chunk in chunks:
        assert len(chunk.split()) <= 150
