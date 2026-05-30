"""
FastMCP server exposing the Customer Service Data Analyst agent tools.

Start the server
----------------
    python -m mcp_service.server          # from the project root
    # or, equivalently:
    python mcp_service/server.py

Connect a client (Python example)
----------------------------------
    from fastmcp import Client
    import asyncio

    async def main():
        async with Client("http://localhost:8000/mcp") as client:
            result = await client.call_tool("mcp_list_categories", {})
            print(result)

    asyncio.run(main())
"""

import json
import os
import sys
from pathlib import Path
from typing import Optional

# Allow ``import tools`` to resolve when this file is launched directly as a
# script. When run via ``python -m mcp_service.server`` this is a no-op.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Bootstrap dataset before importing tools
# ---------------------------------------------------------------------------

DEFAULT_DATASET_PATH = os.getenv(
    "DATASET_PATH", str(_PROJECT_ROOT / "data" / "customer_support.parquet")
)


def _ensure_and_load_dataset(path: str) -> None:
    if not Path(path).exists():
        print(f"Dataset not found at '{path}'. Downloading from HuggingFace …")
        try:
            from datasets import load_dataset as hf_load

            ds = hf_load("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
            df = ds["train"].to_pandas()  # type: ignore[union-attr]
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)
            print(f"Saved to '{path}' ({len(df):,} rows).")
        except Exception as exc:
            print(f"ERROR: {exc}")
            sys.exit(1)

    from tools import load_dataset
    load_dataset(path)
    print(f"Dataset loaded from '{path}'.")


_ensure_and_load_dataset(DEFAULT_DATASET_PATH)

# ---------------------------------------------------------------------------
# Import tool implementations (dataset already loaded)
# ---------------------------------------------------------------------------

from tools import (  # noqa: E402
    count_rows,
    get_agent_responses_sample,
    get_dataset_schema,
    intent_distribution,
    list_categories,
    search_by_keyword,
    show_examples,
)

# ---------------------------------------------------------------------------
# FastMCP server
# ---------------------------------------------------------------------------

mcp = FastMCP(
    name="customer-service-analyst",
    instructions=(
        "Tools for analysing the Bitext Customer Service Tagged Training Dataset. "
        "Use these to answer questions about categories, intents, and example rows."
    ),
)


# ── Tool 1 ──────────────────────────────────────────────────────────────────

@mcp.tool()
def mcp_list_categories() -> str:
    """
    Return all unique category labels in the dataset with their row counts.
    Use this first to understand what topics exist.
    """
    return list_categories.invoke({})


# ── Tool 2 ──────────────────────────────────────────────────────────────────

@mcp.tool()
def mcp_count_rows(
    category: Optional[str] = None,
    intent: Optional[str] = None,
) -> str:
    """
    Count dataset rows matching optional category and/or intent filters.

    Args:
        category: Filter by category name (case-insensitive). Optional.
        intent:   Filter by intent name (case-insensitive). Optional.

    Returns:
        JSON string with 'count' and 'filter' description.
    """
    return count_rows.invoke({"category": category, "intent": intent})


# ── Tool 3 ──────────────────────────────────────────────────────────────────

@mcp.tool()
def mcp_show_examples(
    n: int = 5,
    category: Optional[str] = None,
    intent: Optional[str] = None,
    offset: int = 0,
) -> str:
    """
    Retrieve example rows from the dataset.

    Args:
        n:        Number of examples to return (1–50, default 5).
        category: Filter by category (optional).
        intent:   Filter by intent (optional).
        offset:   Row offset for paging (default 0).

    Returns:
        JSON string with 'examples', 'total_matching', 'offset', 'returned'.
    """
    return show_examples.invoke(
        {"n": n, "category": category, "intent": intent, "offset": offset}
    )


# ── Tool 4 ──────────────────────────────────────────────────────────────────

@mcp.tool()
def mcp_intent_distribution(
    category: Optional[str] = None,
    top_n: int = 10,
) -> str:
    """
    Compute the frequency distribution of intents.

    Args:
        category: Restrict to this category (optional; default = all rows).
        top_n:    Number of top intents to return (default 10).

    Returns:
        JSON string with 'top_intents' list containing intent, count, pct.
    """
    return intent_distribution.invoke({"category": category, "top_n": top_n})


# ── Tool 5 ──────────────────────────────────────────────────────────────────

@mcp.tool()
def mcp_search_by_keyword(keyword: str, n: int = 5) -> str:
    """
    Search for rows whose customer utterance contains a keyword or phrase.

    Args:
        keyword: Keyword or phrase to search for (case-insensitive).
        n:       Maximum matches to return (default 5).

    Returns:
        JSON string with matching 'examples'.
    """
    return search_by_keyword.invoke({"keyword": keyword, "n": n})


# ── Tool 6 ──────────────────────────────────────────────────────────────────

@mcp.tool()
def mcp_get_dataset_schema() -> str:
    """
    Return column names, dtypes, and sample values for every column.
    Use this to understand the structure of the dataset.
    """
    return get_dataset_schema.invoke({})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.getenv("MCP_PORT", "8000"))
    print(f"Starting FastMCP server on http://localhost:{port} …")
    mcp.run(transport="streamable-http", host="0.0.0.0", port=port)
