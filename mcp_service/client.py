"""
Bridge that lets the LangGraph agent consume tools from a running FastMCP
server over HTTP, instead of importing them in-process from ``tools.py``.

This demonstrates the full MCP integration end-to-end: ``mcp_service.server``
exposes the tools, and the agent connects to it as an MCP client.

Start the server first (``python -m mcp_service.server``), then run the CLI
with the ``--mcp`` flag (see ``main.py``).
"""

from __future__ import annotations

import os

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

# Default endpoint for the FastMCP streamable-http server in mcp_service.server.
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8000/mcp")

# Logical name for the server connection; surfaced in adapter error messages.
SERVER_NAME = "customer-service-analyst"


async def load_mcp_tools(url: str = MCP_SERVER_URL) -> list[BaseTool]:
    """
    Connect to the running FastMCP server at *url* and return its tools wrapped
    as LangChain ``BaseTool`` objects, ready to bind to an LLM and drop into a
    ``ToolNode``.

    Each returned tool opens its own short-lived session per invocation, so the
    tools can be created in one event loop and invoked later in another.
    """
    client = MultiServerMCPClient(
        {
            SERVER_NAME: {
                "url": url,
                "transport": "streamable_http",
            }
        }
    )
    return await client.get_tools()
