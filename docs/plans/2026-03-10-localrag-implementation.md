# LocalRAG Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a personal local knowledge base with CLI + API, supporting multi-format document import, hybrid search, and RAG Q&A.

**Architecture:** FastAPI provides REST API, Typer provides CLI. Documents are parsed, chunked, and embedded via pluggable model providers. Metadata stored in SQLite, vectors in ChromaDB. RAG pipeline retrieves relevant chunks and streams LLM answers.

**Tech Stack:** Python, Typer, FastAPI, SQLAlchemy, ChromaDB, PyMuPDF, BeautifulSoup4, OpenAI SDK, tiktoken

---

### Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `localrag/__init__.py`
- Create: `localrag/cli.py`
- Create: `config.yaml`
- Create: `tests/__init__.py`

**Step 1: Create pyproject.toml**

```toml
[project]
name = "localrag"
version = "0.1.0"
description = "Personal local knowledge base with RAG"
requires-python = ">=3.10"
dependencies = [
    "typer>=0.9.0",
    "fastapi>=0.104.0",
    "uvicorn>=0.24.0",
    "chromadb>=0.4.0",
    "sqlalchemy>=2.0.0",
    "pymupdf>=1.23.0",
    "beautifulsoup4>=4.12.0",
    "httpx>=0.25.0",
    "openai>=1.0.0",
    "tiktoken>=0.5.0",
    "pyyaml>=6.0",
    "python-multipart>=0.0.6",
]

[project.optional-dependencies]
dev = ["pytest>=7.0", "pytest-asyncio>=0.21.0"]

[project.scripts]
localrag = "localrag.cli:app"

[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.backends._legacy:_Backend"
```

**Step 2: Create default config.yaml**

```yaml
storage:
  data_dir: "./data"

embedding:
  provider: "openai"           # openai | ollama | openai_compat
  model: "text-embedding-3-small"
  base_url: null
  api_key: null

llm:
  provider: "openai"           # openai | ollama | openai_compat
  model: "gpt-4o-mini"
  base_url: null
  api_key: null

chunking:
  chunk_size: 500
  overlap: 50

search:
  top_k: 5
```

**Step 3: Create minimal CLI entry point**

```python
# localrag/cli.py
import typer

app = typer.Typer(name="localrag", help="Personal local knowledge base with RAG")

@app.command()
def version():
    """Show version."""
    typer.echo("localrag v0.1.0")

if __name__ == "__main__":
    app()
```

**Step 4: Create __init__.py files**

```python
# localrag/__init__.py
__version__ = "0.1.0"
```

```python
# tests/__init__.py
```

**Step 5: Install and verify**

Run: `cd /Users/ruil/Documents/GitHub/localrag && pip install -e ".[dev]"`
Run: `localrag version`
Expected: `localrag v0.1.0`

**Step 6: Initialize git and commit**

```bash
git init
echo "__pycache__/\n*.pyc\n*.egg-info/\ndata/\n.env\ndist/\nbuild/" > .gitignore
git add .
git commit -m "feat: project scaffolding with CLI entry point"
```

---

### Task 2: Config Management

**Files:**
- Create: `localrag/config.py`
- Create: `tests/test_config.py`

**Step 1: Write the failing test**

```python
# tests/test_config.py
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
        assert config.chunking.overlap == 50  # default preserved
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
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL - cannot import Config

**Step 3: Write implementation**

```python
# localrag/config.py
from __future__ import annotations
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Optional

import yaml

_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"


@dataclass
class StorageConfig:
    data_dir: str = "./data"


@dataclass
class EmbeddingConfig:
    provider: str = "openai"
    model: str = "text-embedding-3-small"
    base_url: Optional[str] = None
    api_key: Optional[str] = None


@dataclass
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    base_url: Optional[str] = None
    api_key: Optional[str] = None


@dataclass
class ChunkingConfig:
    chunk_size: int = 500
    overlap: int = 50


@dataclass
class SearchConfig:
    top_k: int = 5


@dataclass
class Config:
    storage: StorageConfig = field(default_factory=StorageConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    search: SearchConfig = field(default_factory=SearchConfig)

    _config_path: Optional[str] = field(default=None, repr=False)

    def __init__(self, config_path: Optional[str] = None):
        self.storage = StorageConfig()
        self.embedding = EmbeddingConfig()
        self.llm = LLMConfig()
        self.chunking = ChunkingConfig()
        self.search = SearchConfig()
        self._config_path = config_path

        # Load from file
        path = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH
        if path.exists():
            with open(path) as f:
                data = yaml.safe_load(f) or {}
            self._apply_dict(data)

        # Environment variable overrides: LOCALRAG_<SECTION>_<KEY>
        self._apply_env_overrides()

    def _apply_dict(self, data: dict):
        section_map = {
            "storage": self.storage,
            "embedding": self.embedding,
            "llm": self.llm,
            "chunking": self.chunking,
            "search": self.search,
        }
        for section_name, section_obj in section_map.items():
            if section_name in data and isinstance(data[section_name], dict):
                for key, value in data[section_name].items():
                    if hasattr(section_obj, key):
                        expected_type = type(getattr(section_obj, key))
                        if expected_type == int and not isinstance(value, int):
                            value = int(value)
                        setattr(section_obj, key, value)

    def _apply_env_overrides(self):
        section_map = {
            "storage": self.storage,
            "embedding": self.embedding,
            "llm": self.llm,
            "chunking": self.chunking,
            "search": self.search,
        }
        for section_name, section_obj in section_map.items():
            for f in fields(section_obj):
                env_key = f"LOCALRAG_{section_name.upper()}_{f.name.upper()}"
                env_val = os.environ.get(env_key)
                if env_val is not None:
                    expected_type = type(getattr(section_obj, f.name))
                    if expected_type == int:
                        env_val = int(env_val)
                    setattr(section_obj, f.name, env_val)

    def set(self, dotted_key: str, value):
        section_name, key = dotted_key.split(".", 1)
        section_map = {
            "storage": self.storage,
            "embedding": self.embedding,
            "llm": self.llm,
            "chunking": self.chunking,
            "search": self.search,
        }
        section = section_map[section_name]
        expected_type = type(getattr(section, key))
        if expected_type == int and not isinstance(value, int):
            value = int(value)
        setattr(section, key, value)

    def save(self, path: Optional[str] = None):
        path = Path(path or self._config_path or _DEFAULT_CONFIG_PATH)
        data = {
            "storage": {"data_dir": self.storage.data_dir},
            "embedding": {
                "provider": self.embedding.provider,
                "model": self.embedding.model,
                "base_url": self.embedding.base_url,
                "api_key": self.embedding.api_key,
            },
            "llm": {
                "provider": self.llm.provider,
                "model": self.llm.model,
                "base_url": self.llm.base_url,
                "api_key": self.llm.api_key,
            },
            "chunking": {
                "chunk_size": self.chunking.chunk_size,
                "overlap": self.chunking.overlap,
            },
            "search": {"top_k": self.search.top_k},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(data, f, default_flow_style=False)
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: all 4 tests PASS

**Step 5: Commit**

```bash
git add localrag/config.py tests/test_config.py
git commit -m "feat: config management with file/env support"
```

---

### Task 3: SQLite Database Layer

**Files:**
- Create: `localrag/storage/__init__.py`
- Create: `localrag/storage/database.py`
- Create: `localrag/models.py`
- Create: `tests/test_database.py`

**Step 1: Write the failing test**

```python
# tests/test_database.py
import tempfile
import os
from localrag.storage.database import Database
from localrag.models import Document, Chunk

def test_create_document():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(os.path.join(tmpdir, "test.db"))
        doc = db.add_document(
            title="Test Doc",
            file_path="/tmp/test.md",
            file_type="md",
            content="Hello world",
            tags=["test", "demo"],
            chunk_count=1,
        )
        assert doc.id is not None
        assert doc.title == "Test Doc"
        assert doc.tags == ["test", "demo"]

def test_list_documents():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(os.path.join(tmpdir, "test.db"))
        db.add_document(title="A", file_path="/a", file_type="md", content="a", tags=[], chunk_count=0)
        db.add_document(title="B", file_path="/b", file_type="txt", content="b", tags=["x"], chunk_count=0)
        docs = db.list_documents()
        assert len(docs) == 2

def test_list_documents_by_tag():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(os.path.join(tmpdir, "test.db"))
        db.add_document(title="A", file_path="/a", file_type="md", content="a", tags=["python"], chunk_count=0)
        db.add_document(title="B", file_path="/b", file_type="txt", content="b", tags=["rust"], chunk_count=0)
        docs = db.list_documents(tag="python")
        assert len(docs) == 1
        assert docs[0].title == "A"

def test_delete_document():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(os.path.join(tmpdir, "test.db"))
        doc = db.add_document(title="A", file_path="/a", file_type="md", content="a", tags=[], chunk_count=0)
        db.delete_document(doc.id)
        assert len(db.list_documents()) == 0

def test_add_and_get_chunks():
    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(os.path.join(tmpdir, "test.db"))
        doc = db.add_document(title="A", file_path="/a", file_type="md", content="a", tags=[], chunk_count=2)
        db.add_chunk(document_id=doc.id, chunk_index=0, content="chunk 0", chromadb_id="c0")
        db.add_chunk(document_id=doc.id, chunk_index=1, content="chunk 1", chromadb_id="c1")
        chunks = db.get_chunks(doc.id)
        assert len(chunks) == 2
        assert chunks[0].content == "chunk 0"
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_database.py -v`
Expected: FAIL - cannot import

**Step 3: Write models.py**

```python
# localrag/models.py
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class Document:
    id: Optional[int] = None
    title: str = ""
    file_path: str = ""
    file_type: str = ""
    content: str = ""
    tags: list[str] = field(default_factory=list)
    chunk_count: int = 0
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


@dataclass
class Chunk:
    id: Optional[int] = None
    document_id: int = 0
    chunk_index: int = 0
    content: str = ""
    chromadb_id: str = ""
```

**Step 4: Write database.py**

```python
# localrag/storage/__init__.py
```

```python
# localrag/storage/database.py
from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path

import sqlalchemy as sa
from sqlalchemy import create_engine, MetaData, Table, Column, Integer, String, Text, DateTime

from localrag.models import Document, Chunk

metadata = MetaData()

documents_table = Table(
    "documents", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("title", String, nullable=False),
    Column("file_path", String, nullable=False),
    Column("file_type", String, nullable=False),
    Column("content", Text, nullable=False),
    Column("tags", Text, nullable=False, default="[]"),
    Column("chunk_count", Integer, nullable=False, default=0),
    Column("created_at", DateTime, default=datetime.utcnow),
    Column("updated_at", DateTime, default=datetime.utcnow, onupdate=datetime.utcnow),
)

chunks_table = Table(
    "chunks", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("document_id", Integer, sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
    Column("chunk_index", Integer, nullable=False),
    Column("content", Text, nullable=False),
    Column("chromadb_id", String, nullable=False),
)


class Database:
    def __init__(self, db_path: str):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{db_path}", echo=False)
        metadata.create_all(self.engine)

    def add_document(self, title: str, file_path: str, file_type: str,
                     content: str, tags: list[str], chunk_count: int) -> Document:
        now = datetime.utcnow()
        with self.engine.connect() as conn:
            result = conn.execute(
                documents_table.insert().values(
                    title=title, file_path=file_path, file_type=file_type,
                    content=content, tags=json.dumps(tags), chunk_count=chunk_count,
                    created_at=now, updated_at=now,
                )
            )
            conn.commit()
            doc_id = result.inserted_primary_key[0]
        return Document(id=doc_id, title=title, file_path=file_path, file_type=file_type,
                        content=content, tags=tags, chunk_count=chunk_count,
                        created_at=now, updated_at=now)

    def list_documents(self, tag: str | None = None) -> list[Document]:
        with self.engine.connect() as conn:
            query = sa.select(documents_table)
            rows = conn.execute(query).fetchall()
        docs = []
        for row in rows:
            doc = Document(
                id=row.id, title=row.title, file_path=row.file_path,
                file_type=row.file_type, content=row.content,
                tags=json.loads(row.tags), chunk_count=row.chunk_count,
                created_at=row.created_at, updated_at=row.updated_at,
            )
            if tag and tag not in doc.tags:
                continue
            docs.append(doc)
        return docs

    def get_document(self, doc_id: int) -> Document | None:
        with self.engine.connect() as conn:
            row = conn.execute(
                sa.select(documents_table).where(documents_table.c.id == doc_id)
            ).fetchone()
        if not row:
            return None
        return Document(
            id=row.id, title=row.title, file_path=row.file_path,
            file_type=row.file_type, content=row.content,
            tags=json.loads(row.tags), chunk_count=row.chunk_count,
            created_at=row.created_at, updated_at=row.updated_at,
        )

    def update_tags(self, doc_id: int, tags: list[str]):
        with self.engine.connect() as conn:
            conn.execute(
                documents_table.update().where(documents_table.c.id == doc_id).values(
                    tags=json.dumps(tags), updated_at=datetime.utcnow()
                )
            )
            conn.commit()

    def delete_document(self, doc_id: int):
        with self.engine.connect() as conn:
            conn.execute(chunks_table.delete().where(chunks_table.c.document_id == doc_id))
            conn.execute(documents_table.delete().where(documents_table.c.id == doc_id))
            conn.commit()

    def add_chunk(self, document_id: int, chunk_index: int, content: str, chromadb_id: str) -> Chunk:
        with self.engine.connect() as conn:
            result = conn.execute(
                chunks_table.insert().values(
                    document_id=document_id, chunk_index=chunk_index,
                    content=content, chromadb_id=chromadb_id,
                )
            )
            conn.commit()
            chunk_id = result.inserted_primary_key[0]
        return Chunk(id=chunk_id, document_id=document_id, chunk_index=chunk_index,
                     content=content, chromadb_id=chromadb_id)

    def get_chunks(self, document_id: int) -> list[Chunk]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                sa.select(chunks_table)
                .where(chunks_table.c.document_id == document_id)
                .order_by(chunks_table.c.chunk_index)
            ).fetchall()
        return [
            Chunk(id=r.id, document_id=r.document_id, chunk_index=r.chunk_index,
                  content=r.content, chromadb_id=r.chromadb_id)
            for r in rows
        ]

    def get_chunks_by_chromadb_ids(self, chromadb_ids: list[str]) -> list[Chunk]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                sa.select(chunks_table).where(chunks_table.c.chromadb_id.in_(chromadb_ids))
            ).fetchall()
        return [
            Chunk(id=r.id, document_id=r.document_id, chunk_index=r.chunk_index,
                  content=r.content, chromadb_id=r.chromadb_id)
            for r in rows
        ]
```

**Step 5: Run test to verify it passes**

Run: `pytest tests/test_database.py -v`
Expected: all 5 tests PASS

**Step 6: Commit**

```bash
git add localrag/models.py localrag/storage/ tests/test_database.py
git commit -m "feat: SQLite database layer with document and chunk management"
```

---

### Task 4: File Parser

**Files:**
- Create: `localrag/core/__init__.py`
- Create: `localrag/core/parser.py`
- Create: `tests/test_parser.py`

**Step 1: Write the failing test**

```python
# tests/test_parser.py
import tempfile
import os
from localrag.core.parser import parse_file, parse_url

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
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_parser.py -v`
Expected: FAIL

**Step 3: Write implementation**

```python
# localrag/core/__init__.py
```

```python
# localrag/core/parser.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup


@dataclass
class ParseResult:
    title: str
    content: str
    file_type: str
    file_path: str


TEXT_EXTENSIONS = {".md", ".markdown", ".txt", ".rst", ".log", ".csv", ".json", ".yaml", ".yml", ".toml", ".xml"}
CODE_EXTENSIONS = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".c", ".cpp", ".h", ".hpp",
                   ".rb", ".php", ".swift", ".kt", ".sh", ".bash", ".zsh", ".sql", ".css", ".scss", ".vue", ".svelte"}
HTML_EXTENSIONS = {".html", ".htm"}


def parse_file(file_path: str) -> ParseResult:
    path = Path(file_path)
    suffix = path.suffix.lower()
    file_type = suffix.lstrip(".")

    if suffix == ".pdf":
        return _parse_pdf(path, file_type)
    elif suffix in HTML_EXTENSIONS:
        return _parse_html(path, file_type)
    elif suffix == ".md" or suffix == ".markdown":
        return _parse_markdown(path, file_type)
    elif suffix in TEXT_EXTENSIONS or suffix in CODE_EXTENSIONS:
        return _parse_text(path, file_type)
    else:
        # Try to read as text, return empty if binary
        return _parse_text(path, file_type)


def parse_url(url: str) -> ParseResult:
    import httpx
    resp = httpx.get(url, follow_redirects=True, timeout=30)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else url
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    return ParseResult(title=title, content=text, file_type="url", file_path=url)


def _parse_markdown(path: Path, file_type: str) -> ParseResult:
    content = path.read_text(encoding="utf-8", errors="replace")
    title = path.stem
    for line in content.splitlines():
        line = line.strip()
        if line.startswith("# "):
            title = line[2:].strip()
            break
    return ParseResult(title=title, content=content, file_type=file_type, file_path=str(path))


def _parse_text(path: Path, file_type: str) -> ParseResult:
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
        # Check if content is mostly binary
        if "\x00" in content:
            return ParseResult(title=path.stem, content="", file_type=file_type, file_path=str(path))
    except Exception:
        return ParseResult(title=path.stem, content="", file_type=file_type, file_path=str(path))
    return ParseResult(title=path.stem, content=content, file_type=file_type, file_path=str(path))


def _parse_html(path: Path, file_type: str) -> ParseResult:
    raw = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else path.stem
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    return ParseResult(title=title, content=text, file_type=file_type, file_path=str(path))


def _parse_pdf(path: Path, file_type: str) -> ParseResult:
    import fitz  # pymupdf
    doc = fitz.open(str(path))
    title = doc.metadata.get("title", "") or path.stem
    pages = []
    for page in doc:
        pages.append(page.get_text())
    doc.close()
    return ParseResult(title=title, content="\n".join(pages), file_type=file_type, file_path=str(path))
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_parser.py -v`
Expected: all 5 tests PASS

**Step 5: Commit**

```bash
git add localrag/core/ tests/test_parser.py
git commit -m "feat: file parser supporting md, txt, html, pdf, code files"
```

---

### Task 5: Text Chunker

**Files:**
- Create: `localrag/core/chunker.py`
- Create: `tests/test_chunker.py`

**Step 1: Write the failing test**

```python
# tests/test_chunker.py
from localrag.core.chunker import chunk_text

def test_short_text_single_chunk():
    chunks = chunk_text("Hello world", chunk_size=500, overlap=50)
    assert len(chunks) == 1
    assert chunks[0] == "Hello world"

def test_long_text_multiple_chunks():
    # Create text with clear paragraph boundaries
    paragraphs = [f"Paragraph {i}. " + "word " * 50 for i in range(10)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    # Verify overlap: end of chunk N should appear at start of chunk N+1
    for i in range(len(chunks) - 1):
        # chunks should not be identical
        assert chunks[i] != chunks[i + 1]

def test_empty_text():
    chunks = chunk_text("", chunk_size=500, overlap=50)
    assert chunks == []

def test_respects_chunk_size():
    text = "word " * 1000
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    # Each chunk should be roughly within chunk_size tokens
    for chunk in chunks:
        # Allow some flexibility (token count != word count)
        assert len(chunk.split()) <= 150  # generous upper bound
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_chunker.py -v`
Expected: FAIL

**Step 3: Write implementation**

```python
# localrag/core/chunker.py
from __future__ import annotations

import tiktoken


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50, model: str = "cl100k_base") -> list[str]:
    """Split text into overlapping chunks by token count."""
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
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_chunker.py -v`
Expected: all 4 tests PASS

**Step 5: Commit**

```bash
git add localrag/core/chunker.py tests/test_chunker.py
git commit -m "feat: token-based text chunker with overlap"
```

---

### Task 6: Model Providers (Embedding + LLM)

**Files:**
- Create: `localrag/providers/__init__.py`
- Create: `localrag/providers/base.py`
- Create: `localrag/providers/openai_provider.py`
- Create: `localrag/providers/ollama.py`
- Create: `localrag/providers/openai_compat.py`
- Create: `tests/test_providers.py`

**Step 1: Write the failing test**

```python
# tests/test_providers.py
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
    provider = create_embedding_provider(config.embedding)
    assert isinstance(provider, EmbeddingProvider)

def test_create_llm_provider():
    config = Config()
    config.llm.provider = "openai"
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
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_providers.py -v`
Expected: FAIL

**Step 3: Write base classes**

```python
# localrag/providers/base.py
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import AsyncIterator


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of texts."""
        ...


class LLMProvider(ABC):
    @abstractmethod
    def chat(self, messages: list[dict], temperature: float = 0.7) -> str:
        """Send messages and get a response."""
        ...

    @abstractmethod
    async def chat_stream(self, messages: list[dict], temperature: float = 0.7) -> AsyncIterator[str]:
        """Send messages and stream the response."""
        ...
```

**Step 4: Write OpenAI provider**

```python
# localrag/providers/openai_provider.py
from __future__ import annotations
from typing import AsyncIterator

from openai import OpenAI, AsyncOpenAI

from localrag.providers.base import EmbeddingProvider, LLMProvider


class OpenAIEmbedding(EmbeddingProvider):
    def __init__(self, model: str = "text-embedding-3-small", api_key: str | None = None,
                 base_url: str | None = None):
        kwargs = {}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self.client.embeddings.create(input=texts, model=self.model)
        return [item.embedding for item in resp.data]


class OpenAILLM(LLMProvider):
    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None,
                 base_url: str | None = None):
        kwargs = {}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.async_client = AsyncOpenAI(**kwargs)
        self.model = model

    def chat(self, messages: list[dict], temperature: float = 0.7) -> str:
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=temperature
        )
        return resp.choices[0].message.content or ""

    async def chat_stream(self, messages: list[dict], temperature: float = 0.7) -> AsyncIterator[str]:
        stream = await self.async_client.chat.completions.create(
            model=self.model, messages=messages, temperature=temperature, stream=True
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
```

**Step 5: Write Ollama provider**

```python
# localrag/providers/ollama.py
from __future__ import annotations
from typing import AsyncIterator

import httpx

from localrag.providers.base import EmbeddingProvider, LLMProvider


class OllamaEmbedding(EmbeddingProvider):
    def __init__(self, model: str = "nomic-embed-text", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def embed(self, texts: list[str]) -> list[list[float]]:
        results = []
        for text in texts:
            resp = httpx.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": text},
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            results.append(data["embeddings"][0])
        return results


class OllamaLLM(LLMProvider):
    def __init__(self, model: str = "llama3", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def chat(self, messages: list[dict], temperature: float = 0.7) -> str:
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={"model": self.model, "messages": messages, "stream": False,
                  "options": {"temperature": temperature}},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    async def chat_stream(self, messages: list[dict], temperature: float = 0.7) -> AsyncIterator[str]:
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json={"model": self.model, "messages": messages, "stream": True,
                      "options": {"temperature": temperature}},
                timeout=120,
            ) as resp:
                import json
                async for line in resp.aiter_lines():
                    if line:
                        data = json.loads(line)
                        content = data.get("message", {}).get("content", "")
                        if content:
                            yield content
```

**Step 6: Write OpenAI-compatible provider**

```python
# localrag/providers/openai_compat.py
from localrag.providers.openai_provider import OpenAIEmbedding, OpenAILLM


class OpenAICompatEmbedding(OpenAIEmbedding):
    """For any API that follows OpenAI format (DeepSeek, Qwen, GLM, vLLM, LM Studio, etc.)"""
    def __init__(self, model: str, base_url: str, api_key: str = "not-needed"):
        super().__init__(model=model, api_key=api_key, base_url=base_url)


class OpenAICompatLLM(OpenAILLM):
    """For any API that follows OpenAI format."""
    def __init__(self, model: str, base_url: str, api_key: str = "not-needed"):
        super().__init__(model=model, api_key=api_key, base_url=base_url)
```

**Step 7: Write factory in __init__.py**

```python
# localrag/providers/__init__.py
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
    else:  # openai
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
    else:  # openai
        from localrag.providers.openai_provider import OpenAILLM
        return OpenAILLM(
            model=config.model,
            api_key=config.api_key,
            base_url=config.base_url,
        )
```

**Step 8: Run test to verify it passes**

Run: `pytest tests/test_providers.py -v`
Expected: all 5 tests PASS

**Step 9: Commit**

```bash
git add localrag/providers/ tests/test_providers.py
git commit -m "feat: pluggable model providers (OpenAI, Ollama, OpenAI-compat)"
```

---

### Task 7: ChromaDB Vector Store

**Files:**
- Create: `localrag/storage/vectorstore.py`
- Create: `tests/test_vectorstore.py`

**Step 1: Write the failing test**

```python
# tests/test_vectorstore.py
import tempfile
from localrag.storage.vectorstore import VectorStore

class FakeEmbedding:
    def embed(self, texts):
        # Return deterministic fake embeddings
        return [[float(hash(t) % 100) / 100.0] * 384 for t in texts]

def test_add_and_query():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VectorStore(persist_dir=tmpdir, embedding_provider=FakeEmbedding())
        ids = store.add(texts=["hello world", "foo bar"], metadatas=[{"doc_id": 1}, {"doc_id": 1}])
        assert len(ids) == 2
        results = store.query("hello", top_k=1)
        assert len(results) == 1
        assert "id" in results[0]

def test_delete():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VectorStore(persist_dir=tmpdir, embedding_provider=FakeEmbedding())
        ids = store.add(texts=["hello", "world"], metadatas=[{"doc_id": 1}, {"doc_id": 1}])
        store.delete(ids)
        results = store.query("hello", top_k=5)
        assert len(results) == 0

def test_delete_by_doc_id():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = VectorStore(persist_dir=tmpdir, embedding_provider=FakeEmbedding())
        store.add(texts=["a", "b"], metadatas=[{"doc_id": 1}, {"doc_id": 2}])
        store.delete_by_doc_id(1)
        results = store.query("a", top_k=5)
        # Only doc_id=2 should remain
        assert all(r["metadata"]["doc_id"] == 2 for r in results)
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_vectorstore.py -v`
Expected: FAIL

**Step 3: Write implementation**

```python
# localrag/storage/vectorstore.py
from __future__ import annotations
import uuid

import chromadb
from chromadb.config import Settings

from localrag.providers.base import EmbeddingProvider


class VectorStore:
    def __init__(self, persist_dir: str, embedding_provider: EmbeddingProvider,
                 collection_name: str = "localrag"):
        self.client = chromadb.Client(Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=persist_dir,
            anonymized_telemetry=False,
        )) if hasattr(Settings, "chroma_db_impl") else chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self.embedding_provider = embedding_provider
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, texts: list[str], metadatas: list[dict]) -> list[str]:
        ids = [str(uuid.uuid4()) for _ in texts]
        embeddings = self.embedding_provider.embed(texts)
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        return ids

    def query(self, text: str, top_k: int = 5) -> list[dict]:
        embeddings = self.embedding_provider.embed([text])
        results = self.collection.query(
            query_embeddings=embeddings,
            n_results=top_k,
        )
        items = []
        if results["ids"] and results["ids"][0]:
            for i, id_ in enumerate(results["ids"][0]):
                items.append({
                    "id": id_,
                    "document": results["documents"][0][i] if results["documents"] else "",
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "distance": results["distances"][0][i] if results["distances"] else 0,
                })
        return items

    def delete(self, ids: list[str]):
        if ids:
            self.collection.delete(ids=ids)

    def delete_by_doc_id(self, doc_id: int):
        self.collection.delete(where={"doc_id": doc_id})
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_vectorstore.py -v`
Expected: all 3 tests PASS

**Step 5: Commit**

```bash
git add localrag/storage/vectorstore.py tests/test_vectorstore.py
git commit -m "feat: ChromaDB vector store with add/query/delete"
```

---

### Task 8: Document Manager (Core Orchestrator)

**Files:**
- Create: `localrag/core/document.py`
- Create: `tests/test_document_manager.py`

**Step 1: Write the failing test**

```python
# tests/test_document_manager.py
import tempfile
import os
from unittest.mock import MagicMock
from localrag.core.document import DocumentManager
from localrag.config import Config

class FakeEmbedding:
    def embed(self, texts):
        return [[0.1] * 384 for _ in texts]

def _make_manager(tmpdir):
    config = Config()
    config.storage.data_dir = tmpdir
    config.chunking.chunk_size = 50
    config.chunking.overlap = 10
    return DocumentManager(config, embedding_provider=FakeEmbedding())

def test_add_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a test file
        test_file = os.path.join(tmpdir, "test.md")
        with open(test_file, "w") as f:
            f.write("# Test\n\nHello world content here.")
        mgr = _make_manager(tmpdir)
        doc = mgr.add_file(test_file)
        assert doc.title == "Test"
        assert doc.chunk_count > 0

def test_add_directory():
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create test files
        for name in ["a.md", "b.txt"]:
            with open(os.path.join(tmpdir, name), "w") as f:
                f.write(f"Content of {name}")
        mgr = _make_manager(tmpdir)
        docs = mgr.add_directory(tmpdir)
        assert len(docs) == 2

def test_delete():
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = os.path.join(tmpdir, "test.md")
        with open(test_file, "w") as f:
            f.write("# Test\n\nContent.")
        mgr = _make_manager(tmpdir)
        doc = mgr.add_file(test_file)
        mgr.delete(doc.id)
        assert len(mgr.list()) == 0

def test_search():
    with tempfile.TemporaryDirectory() as tmpdir:
        test_file = os.path.join(tmpdir, "test.md")
        with open(test_file, "w") as f:
            f.write("# Python Guide\n\nPython is a programming language.")
        mgr = _make_manager(tmpdir)
        mgr.add_file(test_file)
        results = mgr.search("python")
        assert len(results) > 0
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_document_manager.py -v`
Expected: FAIL

**Step 3: Write implementation**

```python
# localrag/core/document.py
from __future__ import annotations
import os
from pathlib import Path

from localrag.config import Config
from localrag.core.parser import parse_file, parse_url
from localrag.core.chunker import chunk_text
from localrag.models import Document
from localrag.providers.base import EmbeddingProvider
from localrag.storage.database import Database
from localrag.storage.vectorstore import VectorStore


class DocumentManager:
    def __init__(self, config: Config, embedding_provider: EmbeddingProvider):
        data_dir = Path(config.storage.data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.db = Database(str(data_dir / "localrag.db"))
        self.vectorstore = VectorStore(
            persist_dir=str(data_dir / "chroma"),
            embedding_provider=embedding_provider,
        )

    def add_file(self, file_path: str, tags: list[str] | None = None) -> Document:
        result = parse_file(file_path)
        return self._ingest(result.title, result.file_path, result.file_type,
                            result.content, tags or [])

    def add_url(self, url: str, tags: list[str] | None = None) -> Document:
        result = parse_url(url)
        return self._ingest(result.title, result.file_path, result.file_type,
                            result.content, tags or [])

    def add_directory(self, dir_path: str, tags: list[str] | None = None) -> list[Document]:
        docs = []
        for root, _, files in os.walk(dir_path):
            for fname in sorted(files):
                fpath = os.path.join(root, fname)
                try:
                    doc = self.add_file(fpath, tags)
                    if doc.chunk_count > 0:
                        docs.append(doc)
                except Exception:
                    continue
        return docs

    def _ingest(self, title: str, file_path: str, file_type: str,
                content: str, tags: list[str]) -> Document:
        if not content.strip():
            return Document(title=title, file_path=file_path, file_type=file_type,
                            content="", tags=tags, chunk_count=0)

        chunks = chunk_text(content, self.config.chunking.chunk_size, self.config.chunking.overlap)
        doc = self.db.add_document(
            title=title, file_path=file_path, file_type=file_type,
            content=content, tags=tags, chunk_count=len(chunks),
        )

        chromadb_ids = self.vectorstore.add(
            texts=chunks,
            metadatas=[{"doc_id": doc.id, "chunk_index": i} for i in range(len(chunks))],
        )

        for i, (chunk, cid) in enumerate(zip(chunks, chromadb_ids)):
            self.db.add_chunk(document_id=doc.id, chunk_index=i, content=chunk, chromadb_id=cid)

        return doc

    def list(self, tag: str | None = None) -> list[Document]:
        return self.db.list_documents(tag=tag)

    def delete(self, doc_id: int):
        self.vectorstore.delete_by_doc_id(doc_id)
        self.db.delete_document(doc_id)

    def update_tags(self, doc_id: int, tags: list[str]):
        self.db.update_tags(doc_id, tags)

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        k = top_k or self.config.search.top_k
        results = self.vectorstore.query(query, top_k=k)
        # Enrich with document info
        enriched = []
        for r in results:
            doc = self.db.get_document(r["metadata"].get("doc_id"))
            enriched.append({
                "chunk": r["document"],
                "score": 1 - r["distance"],  # cosine distance -> similarity
                "document": doc,
                "chunk_index": r["metadata"].get("chunk_index", 0),
            })
        return enriched
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_document_manager.py -v`
Expected: all 4 tests PASS

**Step 5: Commit**

```bash
git add localrag/core/document.py tests/test_document_manager.py
git commit -m "feat: document manager orchestrating parse/chunk/embed pipeline"
```

---

### Task 9: RAG Engine

**Files:**
- Create: `localrag/core/rag.py`
- Create: `tests/test_rag.py`

**Step 1: Write the failing test**

```python
# tests/test_rag.py
from localrag.core.rag import RAGEngine

class FakeLLM:
    def chat(self, messages, temperature=0.7):
        # Echo back the user message for testing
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
    assert len(messages) == 2  # system + user
    assert "Python is a language" in messages[0]["content"]
    assert "What is Python?" in messages[1]["content"]

def test_ask():
    engine = RAGEngine(llm_provider=FakeLLM())
    chunks = [
        {"chunk": "Python is great.", "score": 0.9, "document": None, "chunk_index": 0},
    ]
    answer = engine.ask("Tell me about Python", chunks)
    assert "Answer based on" in answer
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_rag.py -v`
Expected: FAIL

**Step 3: Write implementation**

```python
# localrag/core/rag.py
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
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_rag.py -v`
Expected: all 2 tests PASS

**Step 5: Commit**

```bash
git add localrag/core/rag.py tests/test_rag.py
git commit -m "feat: RAG engine with prompt building and streaming"
```

---

### Task 10: Search Engine (Hybrid)

**Files:**
- Create: `localrag/core/search.py`
- Create: `tests/test_search.py`

**Step 1: Write the failing test**

```python
# tests/test_search.py
import tempfile
import os
from localrag.core.document import DocumentManager
from localrag.core.search import SearchEngine
from localrag.config import Config

class FakeEmbedding:
    def embed(self, texts):
        # Simple: texts containing "python" get one vector, others get another
        results = []
        for t in texts:
            if "python" in t.lower():
                results.append([1.0] * 384)
            else:
                results.append([0.0] * 384)
        return results

def test_hybrid_search():
    with tempfile.TemporaryDirectory() as tmpdir:
        config = Config()
        config.storage.data_dir = tmpdir
        config.chunking.chunk_size = 50
        mgr = DocumentManager(config, embedding_provider=FakeEmbedding())

        f1 = os.path.join(tmpdir, "python.md")
        with open(f1, "w") as f:
            f.write("# Python\n\nPython is a programming language.")
        mgr.add_file(f1)

        engine = SearchEngine(mgr)
        results = engine.search("python")
        assert len(results) > 0
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_search.py -v`
Expected: FAIL

**Step 3: Write implementation**

```python
# localrag/core/search.py
from __future__ import annotations
from localrag.core.document import DocumentManager


class SearchEngine:
    def __init__(self, doc_manager: DocumentManager):
        self.doc_manager = doc_manager

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        """Hybrid search: semantic (vector) + keyword matching."""
        k = top_k or self.doc_manager.config.search.top_k

        # Semantic search via vector store
        semantic_results = self.doc_manager.search(query, top_k=k)

        # Keyword boost: search SQLite for documents containing query terms
        keyword_doc_ids = set()
        all_docs = self.doc_manager.db.list_documents()
        query_lower = query.lower()
        for doc in all_docs:
            if query_lower in doc.content.lower() or query_lower in doc.title.lower():
                keyword_doc_ids.add(doc.id)

        # Boost score for results that also match keyword
        for result in semantic_results:
            doc = result.get("document")
            if doc and doc.id in keyword_doc_ids:
                result["score"] = min(result["score"] * 1.2, 1.0)  # 20% boost, cap at 1.0
                result["keyword_match"] = True
            else:
                result["keyword_match"] = False

        # Sort by boosted score
        semantic_results.sort(key=lambda x: x["score"], reverse=True)
        return semantic_results[:k]
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_search.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add localrag/core/search.py tests/test_search.py
git commit -m "feat: hybrid search engine with keyword boosting"
```

---

### Task 11: Full CLI Implementation

**Files:**
- Modify: `localrag/cli.py`

**Step 1: Write the full CLI**

```python
# localrag/cli.py
from __future__ import annotations
import json
from pathlib import Path
from typing import Optional

import typer

from localrag import __version__
from localrag.config import Config

app = typer.Typer(name="localrag", help="Personal local knowledge base with RAG")


def _get_config() -> Config:
    return Config()


def _get_manager(config: Config | None = None):
    from localrag.core.document import DocumentManager
    from localrag.providers import create_embedding_provider
    config = config or _get_config()
    embedding = create_embedding_provider(config.embedding)
    return DocumentManager(config, embedding_provider=embedding)


@app.command()
def version():
    """Show version."""
    typer.echo(f"localrag v{__version__}")


@app.command()
def add(
    path: str = typer.Argument(..., help="File path, directory, or URL to add"),
    url: bool = typer.Option(False, "--url", help="Treat path as URL"),
    tags: Optional[str] = typer.Option(None, "--tags", "-t", help="Comma-separated tags"),
):
    """Add a document, directory, or URL to the knowledge base."""
    tag_list = [t.strip() for t in tags.split(",")] if tags else []
    mgr = _get_manager()

    if url:
        doc = mgr.add_url(path, tags=tag_list)
        typer.echo(f"Added URL: {doc.title} ({doc.chunk_count} chunks)")
    elif Path(path).is_dir():
        docs = mgr.add_directory(path, tags=tag_list)
        typer.echo(f"Added {len(docs)} documents from {path}")
    else:
        doc = mgr.add_file(path, tags=tag_list)
        typer.echo(f"Added: {doc.title} ({doc.chunk_count} chunks)")


@app.command("list")
def list_docs(
    tag: Optional[str] = typer.Option(None, "--tag", "-t", help="Filter by tag"),
):
    """List all documents in the knowledge base."""
    mgr = _get_manager()
    docs = mgr.list(tag=tag)
    if not docs:
        typer.echo("No documents found.")
        return
    for doc in docs:
        tags_str = f" [{', '.join(doc.tags)}]" if doc.tags else ""
        typer.echo(f"  [{doc.id}] {doc.title} ({doc.file_type}, {doc.chunk_count} chunks){tags_str}")


@app.command()
def delete(doc_id: int = typer.Argument(..., help="Document ID to delete")):
    """Delete a document from the knowledge base."""
    mgr = _get_manager()
    doc = mgr.db.get_document(doc_id)
    if not doc:
        typer.echo(f"Document {doc_id} not found.")
        raise typer.Exit(1)
    mgr.delete(doc_id)
    typer.echo(f"Deleted: {doc.title}")


@app.command()
def tag(
    doc_id: int = typer.Argument(..., help="Document ID"),
    tags: str = typer.Argument(..., help="Comma-separated tags"),
):
    """Add tags to a document."""
    mgr = _get_manager()
    doc = mgr.db.get_document(doc_id)
    if not doc:
        typer.echo(f"Document {doc_id} not found.")
        raise typer.Exit(1)
    new_tags = list(set(doc.tags + [t.strip() for t in tags.split(",")]))
    mgr.update_tags(doc_id, new_tags)
    typer.echo(f"Tags updated: {new_tags}")


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of results"),
):
    """Search the knowledge base."""
    from localrag.core.search import SearchEngine
    mgr = _get_manager()
    engine = SearchEngine(mgr)
    results = engine.search(query, top_k=top_k)
    if not results:
        typer.echo("No results found.")
        return
    for i, r in enumerate(results, 1):
        doc = r["document"]
        title = doc.title if doc else "Unknown"
        kw = " [keyword]" if r.get("keyword_match") else ""
        typer.echo(f"\n--- Result {i} (score: {r['score']:.3f}){kw} ---")
        typer.echo(f"Source: {title}")
        typer.echo(r["chunk"][:300])


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question to ask"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of context chunks"),
):
    """Ask a question and get an AI-generated answer based on your knowledge base."""
    from localrag.core.search import SearchEngine
    from localrag.core.rag import RAGEngine
    from localrag.providers import create_llm_provider

    config = _get_config()
    mgr = _get_manager(config)
    search_engine = SearchEngine(mgr)
    llm = create_llm_provider(config.llm)
    rag = RAGEngine(llm)

    results = search_engine.search(question, top_k=top_k)
    if not results:
        typer.echo("No relevant documents found in knowledge base.")
        return

    typer.echo("Searching knowledge base...\n")
    answer = rag.ask(question, results)
    typer.echo(answer)
    typer.echo("\n\n--- Sources ---")
    seen = set()
    for r in results:
        doc = r["document"]
        if doc and doc.id not in seen:
            seen.add(doc.id)
            typer.echo(f"  - {doc.title} ({doc.file_path})")


@app.command()
def config(
    key: Optional[str] = typer.Argument(None, help="Config key (e.g. llm.model)"),
    value: Optional[str] = typer.Argument(None, help="New value"),
):
    """View or update configuration."""
    cfg = _get_config()
    if key and value:
        cfg.set(key, value)
        cfg.save()
        typer.echo(f"Set {key} = {value}")
    elif key:
        section, attr = key.split(".", 1)
        section_obj = getattr(cfg, section)
        typer.echo(f"{key} = {getattr(section_obj, attr)}")
    else:
        typer.echo(f"embedding: provider={cfg.embedding.provider} model={cfg.embedding.model}")
        typer.echo(f"llm: provider={cfg.llm.provider} model={cfg.llm.model}")
        typer.echo(f"chunking: size={cfg.chunking.chunk_size} overlap={cfg.chunking.overlap}")
        typer.echo(f"search: top_k={cfg.search.top_k}")
        typer.echo(f"storage: data_dir={cfg.storage.data_dir}")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Host to bind"),
    port: int = typer.Option(8000, help="Port to bind"),
):
    """Start the web API server."""
    import uvicorn
    typer.echo(f"Starting LocalRAG API server on {host}:{port}")
    uvicorn.run("localrag.api:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
```

**Step 2: Verify CLI loads**

Run: `localrag version`
Expected: `localrag v0.1.0`

**Step 3: Commit**

```bash
git add localrag/cli.py
git commit -m "feat: full CLI with add/list/delete/search/ask/config/serve commands"
```

---

### Task 12: FastAPI Web API

**Files:**
- Create: `localrag/api.py`
- Create: `tests/test_api.py`

**Step 1: Write the failing test**

```python
# tests/test_api.py
import tempfile
import os
import pytest
from fastapi.testclient import TestClient

os.environ["LOCALRAG_STORAGE_DATA_DIR"] = tempfile.mkdtemp()

from localrag.api import app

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
```

**Step 2: Run test to verify it fails**

Run: `pytest tests/test_api.py -v`
Expected: FAIL

**Step 3: Write implementation**

```python
# localrag/api.py
from __future__ import annotations
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from localrag.config import Config
from localrag.core.document import DocumentManager
from localrag.core.search import SearchEngine
from localrag.core.rag import RAGEngine
from localrag.providers import create_embedding_provider, create_llm_provider

app = FastAPI(title="LocalRAG", version="0.1.0")

# Global state
_config: Config | None = None
_manager: DocumentManager | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config()
    return _config


def get_manager() -> DocumentManager:
    global _manager
    if _manager is None:
        config = get_config()
        embedding = create_embedding_provider(config.embedding)
        _manager = DocumentManager(config, embedding_provider=embedding)
    return _manager


# --- Models ---

class SearchRequest(BaseModel):
    query: str
    top_k: int = 5

class AskRequest(BaseModel):
    question: str
    top_k: int = 5

class ConfigUpdate(BaseModel):
    key: str
    value: str


# --- Routes ---

@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/config")
def get_config_route():
    cfg = get_config()
    return {
        "embedding": {"provider": cfg.embedding.provider, "model": cfg.embedding.model},
        "llm": {"provider": cfg.llm.provider, "model": cfg.llm.model},
        "chunking": {"chunk_size": cfg.chunking.chunk_size, "overlap": cfg.chunking.overlap},
        "search": {"top_k": cfg.search.top_k},
        "storage": {"data_dir": cfg.storage.data_dir},
    }


@app.put("/api/config")
def update_config(req: ConfigUpdate):
    cfg = get_config()
    try:
        cfg.set(req.key, req.value)
        cfg.save()
    except (KeyError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "ok", "key": req.key, "value": req.value}


@app.get("/api/documents")
def list_documents(tag: Optional[str] = None):
    mgr = get_manager()
    docs = mgr.list(tag=tag)
    return [
        {
            "id": d.id, "title": d.title, "file_path": d.file_path,
            "file_type": d.file_type, "tags": d.tags, "chunk_count": d.chunk_count,
            "created_at": str(d.created_at) if d.created_at else None,
        }
        for d in docs
    ]


@app.post("/api/documents")
async def add_document(
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    tags: Optional[str] = Form(None),
):
    mgr = get_manager()
    tag_list = [t.strip() for t in tags.split(",")] if tags else []

    if url:
        doc = mgr.add_url(url, tags=tag_list)
    elif file:
        import tempfile, os
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=f"_{file.filename}")
        content = await file.read()
        tmp.write(content)
        tmp.close()
        try:
            doc = mgr.add_file(tmp.name, tags=tag_list)
        finally:
            os.unlink(tmp.name)
    else:
        raise HTTPException(status_code=400, detail="Provide either file or url")

    return {"id": doc.id, "title": doc.title, "chunk_count": doc.chunk_count}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int):
    mgr = get_manager()
    doc = mgr.db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    mgr.delete(doc_id)
    return {"status": "deleted", "id": doc_id}


@app.post("/api/search")
def search_documents(req: SearchRequest):
    mgr = get_manager()
    engine = SearchEngine(mgr)
    results = engine.search(req.query, top_k=req.top_k)
    return [
        {
            "chunk": r["chunk"],
            "score": r["score"],
            "keyword_match": r.get("keyword_match", False),
            "document": {
                "id": r["document"].id,
                "title": r["document"].title,
            } if r["document"] else None,
        }
        for r in results
    ]


@app.post("/api/ask")
async def ask_question(req: AskRequest):
    config = get_config()
    mgr = get_manager()
    search_engine = SearchEngine(mgr)
    llm = create_llm_provider(config.llm)
    rag = RAGEngine(llm)

    results = search_engine.search(req.question, top_k=req.top_k)
    if not results:
        return {"answer": "No relevant documents found.", "sources": []}

    async def stream():
        async for token in rag.ask_stream(req.question, results):
            yield token

    return StreamingResponse(stream(), media_type="text/plain")
```

**Step 4: Run test to verify it passes**

Run: `pytest tests/test_api.py -v`
Expected: all 3 tests PASS

**Step 5: Commit**

```bash
git add localrag/api.py tests/test_api.py
git commit -m "feat: FastAPI web API with document/search/ask endpoints"
```

---

### Task 13: Integration Test & Final Polish

**Files:**
- Create: `tests/test_integration.py`

**Step 1: Write integration test**

```python
# tests/test_integration.py
import tempfile
import os
from localrag.config import Config
from localrag.core.document import DocumentManager
from localrag.core.search import SearchEngine
from localrag.core.rag import RAGEngine

class FakeEmbedding:
    def embed(self, texts):
        results = []
        for t in texts:
            vec = [0.0] * 384
            for i, ch in enumerate(t[:384]):
                vec[i] = ord(ch) / 1000.0
            results.append(vec)
        return results

class FakeLLM:
    def chat(self, messages, temperature=0.7):
        return "This is a test answer based on the context."

    async def chat_stream(self, messages, temperature=0.7):
        yield "Test "
        yield "answer."

def test_full_pipeline():
    """Test complete flow: add -> search -> ask."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = Config()
        config.storage.data_dir = tmpdir
        config.chunking.chunk_size = 100

        embedding = FakeEmbedding()
        mgr = DocumentManager(config, embedding_provider=embedding)

        # Create test files
        f1 = os.path.join(tmpdir, "python.md")
        with open(f1, "w") as f:
            f.write("# Python Guide\n\nPython is a versatile programming language.\nIt supports multiple paradigms.")

        f2 = os.path.join(tmpdir, "rust.md")
        with open(f2, "w") as f:
            f.write("# Rust Guide\n\nRust is a systems programming language.\nIt focuses on safety and performance.")

        # Add documents
        doc1 = mgr.add_file(f1, tags=["programming", "python"])
        doc2 = mgr.add_file(f2, tags=["programming", "rust"])
        assert doc1.chunk_count > 0
        assert doc2.chunk_count > 0

        # List
        docs = mgr.list()
        assert len(docs) == 2

        # List by tag
        python_docs = mgr.list(tag="python")
        assert len(python_docs) == 1

        # Search
        engine = SearchEngine(mgr)
        results = engine.search("python programming")
        assert len(results) > 0

        # RAG
        rag = RAGEngine(FakeLLM())
        answer = rag.ask("What is Python?", results)
        assert len(answer) > 0

        # Delete
        mgr.delete(doc1.id)
        assert len(mgr.list()) == 1
```

**Step 2: Run all tests**

Run: `pytest tests/ -v`
Expected: all tests PASS

**Step 3: Commit**

```bash
git add tests/test_integration.py
git commit -m "feat: integration test covering full pipeline"
```

---

Plan complete and saved to `docs/plans/2026-03-10-localrag-implementation.md`. Two execution options:

**1. Subagent-Driven (this session)** - I dispatch fresh subagent per task, review between tasks, fast iteration

**2. Parallel Session (separate)** - Open new session with executing-plans, batch execution with checkpoints

Which approach?