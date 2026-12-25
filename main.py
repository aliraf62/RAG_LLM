"""CLI and interactive entry point for the document assistant."""
from __future__ import annotations

from typing import Optional

import typer

from cli.auth_commands import app as auth_app
from cli.chat_cli_interface import run_chat_interface
from cli.commands import _ping, _query, app as cli_app
from core.auth import restore_session_from_file
from core.config.base_paths import PathValidationError
from core.services.customer_service import customer_service


app = typer.Typer(help="Document Q&A assistant with interactive chat.")
app.add_typer(cli_app, name="cli")
app.add_typer(auth_app, name="auth")
app.command("query")(_query)


@app.command("ping")
def ping():
    """Check the command line without contacting a provider."""
    typer.echo(_ping(""))


@app.command("chat")
def chat_command(
    index_dir: str = typer.Option("", help="Override the vector index directory"),
    top_k: Optional[int] = typer.Option(None, min=1, help="Override the configured retrieval count"),
    customer: Optional[str] = typer.Option(None, help="Customer configuration to load"),
):
    """Start a chat using an existing index."""
    if customer is not None:
        try:
            loaded = customer_service.load_customer(customer)
        except PathValidationError:
            loaded = False
        if not loaded:
            raise typer.BadParameter("Unable to load the requested customer", param_hint="--customer")
    run_chat_interface(index_dir=index_dir, top_k=top_k)


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context):
    """Restore the previous session for interactive and data commands."""
    if ctx.invoked_subcommand != "ping":
        restore_session_from_file()
    if ctx.invoked_subcommand is None:
        run_chat_interface()


if __name__ == "__main__":
    app()
