import typer

app = typer.Typer(name="localrag", help="Personal local knowledge base with RAG", invoke_without_command=True)

@app.callback()
def main(ctx: typer.Context):
    """Personal local knowledge base with RAG."""
    if ctx.invoked_subcommand is None:
        pass

@app.command()
def version():
    """Show version."""
    typer.echo("localrag v0.1.0")

if __name__ == "__main__":
    app()
