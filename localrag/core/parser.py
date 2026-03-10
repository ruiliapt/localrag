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
