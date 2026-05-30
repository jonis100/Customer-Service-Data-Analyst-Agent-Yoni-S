"""
CLI entry point for the Customer Service Data Analyst Agent.

Usage
-----
    python main.py                          # default session
    python main.py --session my_session     # named persistent session
    python main.py --user alice             # set user ID for profile tracking
    python main.py --dataset data/custom.parquet
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

import typer
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule

# ---------------------------------------------------------------------------
# Dataset bootstrap – must happen before importing agent / tools
# ---------------------------------------------------------------------------

DEFAULT_DATASET_PATH = "data/customer_support.parquet"


def _ensure_dataset(path: str) -> None:
    """Download the Bitext dataset from HuggingFace if not present locally."""
    if Path(path).exists():
        return
    print(f"Dataset not found at '{path}'. Downloading from HuggingFace …")
    try:
        from datasets import load_dataset as hf_load

        ds = hf_load("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
        df = ds["train"].to_pandas()  # type: ignore[union-attr]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        print(f"Dataset saved to '{path}' ({len(df):,} rows).")
    except Exception as exc:
        print(f"ERROR: Could not download dataset: {exc}")
        print("Please download it manually and place it at:", path)
        sys.exit(1)


# ---------------------------------------------------------------------------
# CLI app
# ---------------------------------------------------------------------------

app = typer.Typer(add_completion=False)
console = Console()


def _render_chunk(chunk: dict, current_final: Optional[str]) -> Optional[str]:
    """Print reasoning for one LangGraph stream chunk; return final answer if any."""
    final_answer = current_final
    for node_name, node_output in chunk.items():
        if node_name == "router":
            qtype = node_output.get("query_type", "?")
            console.print(
                f"[dim]🔀 Router classified as:[/dim] [bold]{qtype}[/bold]"
            )

        elif node_name == "agent":
            for msg in node_output.get("messages", []):
                if isinstance(msg, AIMessage):
                    if msg.tool_calls:
                        for tc in msg.tool_calls:
                            args_str = ", ".join(
                                f"{k}={v!r}"
                                for k, v in (tc.get("args") or {}).items()
                            )
                            console.print(
                                f"  [cyan]🔧 Tool call:[/cyan] "
                                f"[bold]{tc['name']}[/bold]({args_str})"
                            )
                    elif msg.content:
                        final_answer = msg.content

        elif node_name == "tools":
            for msg in node_output.get("messages", []):
                if isinstance(msg, ToolMessage):
                    try:
                        data = json.loads(msg.content)
                        preview = json.dumps(data, indent=2)[:400]
                    except Exception:
                        preview = str(msg.content)[:400]
                    console.print(
                        f"  [magenta]📋 Observation ({msg.name}):[/magenta]\n"
                        f"[dim]{preview}{'…' if len(str(msg.content)) > 400 else ''}[/dim]"
                    )

        elif node_name == "decline":
            for msg in node_output.get("messages", []):
                if isinstance(msg, AIMessage) and msg.content:
                    final_answer = msg.content

    return final_answer


async def _chat_loop(graph: Any, config: dict, session: str, user: str) -> None:
    """Interactive REPL: stream the graph asynchronously and print results."""
    while True:
        try:
            user_input = console.input("\n[bold green]You:[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            return

        if user_input.lower() in {"exit", "quit", "q"}:
            console.print("[dim]Goodbye![/dim]")
            return

        if not user_input:
            continue

        console.print(Rule(style="dim"))
        final_answer: Optional[str] = None

        try:
            async for chunk in graph.astream(
                {
                    "messages": [HumanMessage(content=user_input)],
                    "session_id": session,
                    "user_id": user,
                    "query_type": None,
                    "iteration_count": 0,
                },
                config=config,
                stream_mode="updates",
            ):
                final_answer = _render_chunk(chunk, final_answer)
        except Exception as exc:
            console.print(f"[red]Agent error:[/red] {exc}")
            continue

        if final_answer:
            console.print(Rule(style="dim"))
            console.print("[bold blue]Agent:[/bold blue]")
            try:
                console.print(Markdown(final_answer))
            except Exception:
                console.print(final_answer)


@app.command()
def run(
    session: str = typer.Option("default", "--session", "-s", help="Session ID for persistent memory"),
    user: str = typer.Option("default_user", "--user", "-u", help="User ID for profile tracking"),
    dataset: str = typer.Option(DEFAULT_DATASET_PATH, "--dataset", "-d", help="Path to dataset file"),
    mcp: bool = typer.Option(False, "--mcp", help="Consume tools from a running FastMCP server instead of importing them in-process."),
    mcp_url: Optional[str] = typer.Option(None, "--mcp-url", help="Override the MCP server URL (default: http://localhost:8000/mcp or $MCP_SERVER_URL)."),
) -> None:
    """
    Interactive CLI for the Customer Service Data Analyst Agent.
    Reasoning steps (tool calls and observations) are printed alongside answers.
    """
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    if not os.getenv("NEBIUS_API_KEY"):
        console.print(
            "[bold red]ERROR:[/bold red] NEBIUS_API_KEY environment variable is not set.\n"
            "Export it before running: export NEBIUS_API_KEY=<your_key>"
        )
        raise typer.Exit(1)

    # In MCP mode the dataset lives in the server process — skip the local load.
    if not mcp:
        _ensure_dataset(dataset)
        from tools import load_dataset
        load_dataset(dataset)

    from agent import build_graph

    asyncio.run(
        _amain(
            session=session,
            user=user,
            use_mcp=mcp,
            mcp_url=mcp_url,
            build_graph=build_graph,
        )
    )


async def _amain(
    *,
    session: str,
    user: str,
    use_mcp: bool,
    mcp_url: Optional[str],
    build_graph: Any,
) -> None:
    """Async entry point: load MCP tools (if requested), build the graph, chat."""
    from memory import get_async_checkpointer

    checkpointer = await get_async_checkpointer()

    tools = None
    tool_source = "local (tools.py)"

    if use_mcp:
        from mcp_service.client import MCP_SERVER_URL, load_mcp_tools

        url = mcp_url or MCP_SERVER_URL
        console.print(f"[dim]Connecting to MCP server at {url} …[/dim]")
        try:
            tools = await load_mcp_tools(url)
        except Exception as exc:
            console.print(
                f"[bold red]ERROR:[/bold red] Could not connect to MCP server at {url}: {exc}\n"
                "Is it running?  Start it with: [bold]python -m mcp_service.server[/bold]"
            )
            raise typer.Exit(1)
        tool_source = f"MCP server at {url}"
        console.print(
            f"[green]Connected — loaded {len(tools)} tools:[/green] "
            + ", ".join(t.name for t in tools)
        )

    graph = build_graph(checkpointer=checkpointer, tools=tools)
    config = {"configurable": {"thread_id": session}}

    console.print(
        Panel(
            f"[bold cyan]Customer Service Data Analyst Agent[/bold cyan]\n"
            f"Session: [yellow]{session}[/yellow]  |  User: [yellow]{user}[/yellow]\n"
            f"Tools: [yellow]{tool_source}[/yellow]\n"
            "Type [bold]exit[/bold] or [bold]quit[/bold] to leave.",
            expand=False,
        )
    )

    try:
        await _chat_loop(graph, config, session, user)
    finally:
        await checkpointer.conn.close()


if __name__ == "__main__":
    app()
