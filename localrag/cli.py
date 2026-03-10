# localrag/cli.py
from __future__ import annotations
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


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context):
    """Personal local knowledge base with RAG."""
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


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
