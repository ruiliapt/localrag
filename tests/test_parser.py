import tempfile
import os
from localrag.core.parser import parse_file

def test_parse_markdown():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
        f.write("# Hello\n\nThis is a test.")
        f.flush()
        result = parse_file(f.name)
        assert result.title == "Hello"
        assert "This is a test" in result.content
        assert result.file_type == "md"
    os.unlink(f.name)

def test_parse_txt():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("Plain text content here.")
        f.flush()
        result = parse_file(f.name)
        assert "Plain text content" in result.content
        assert result.file_type == "txt"
    os.unlink(f.name)

def test_parse_html():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".html", delete=False) as f:
        f.write("<html><head><title>My Page</title></head><body><p>Hello world</p></body></html>")
        f.flush()
        result = parse_file(f.name)
        assert result.title == "My Page"
        assert "Hello world" in result.content
        assert result.file_type == "html"
    os.unlink(f.name)

def test_parse_python():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write("def hello():\n    return 'world'\n")
        f.flush()
        result = parse_file(f.name)
        assert "def hello" in result.content
        assert result.file_type == "py"
    os.unlink(f.name)

def test_parse_unsupported_file():
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".bin", delete=False) as f:
        f.write(b"\x00\x01\x02")
        f.flush()
        result = parse_file(f.name)
        assert result.content == ""
        assert result.file_type == "bin"
    os.unlink(f.name)
