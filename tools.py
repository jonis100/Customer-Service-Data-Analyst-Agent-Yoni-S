"""
Tool definitions for the Customer Service Data Analyst Agent.
Each tool has a Pydantic input schema, clear name, and descriptive docstring.
"""

from __future__ import annotations

import json
from typing import Any, Optional

import pandas as pd
from pydantic import BaseModel, Field
from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# Module-level dataset handle – loaded once and shared across all tools
# ---------------------------------------------------------------------------
_df: Optional[pd.DataFrame] = None


def get_df() -> pd.DataFrame:
    """Return the cached dataset, loading it on first call."""
    global _df
    if _df is None:
        raise RuntimeError(
            "Dataset not loaded. Call load_dataset() before using tools."
        )
    return _df


def load_dataset(path: str = "data/customer_support.parquet") -> None:
    """Load the Bitext customer-support dataset from *path* into memory."""
    global _df
    try:
        if path.endswith(".parquet"):
            _df = pd.read_parquet(path)
        elif path.endswith(".csv"):
            _df = pd.read_csv(path)
        else:
            _df = pd.read_parquet(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load dataset from {path}: {exc}") from exc


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class ListCategoriesInput(BaseModel):
    """Input schema for list_categories – no parameters needed."""

    pass


class CountRowsInput(BaseModel):
    """Input for counting rows, optionally filtered."""

    category: Optional[str] = Field(
        default=None,
        description=(
            "Filter to rows where the 'category' column equals this value "
            "(case-insensitive). Leave blank to count all rows."
        ),
    )
    intent: Optional[str] = Field(
        default=None,
        description=(
            "Filter to rows where the 'intent' column equals this value "
            "(case-insensitive). Leave blank to skip this filter."
        ),
    )


class ShowExamplesInput(BaseModel):
    """Input for retrieving example rows."""

    n: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of example rows to return (1–50).",
    )
    category: Optional[str] = Field(
        default=None,
        description="Restrict examples to this category (case-insensitive).",
    )
    intent: Optional[str] = Field(
        default=None,
        description="Restrict examples to this intent (case-insensitive).",
    )
    offset: int = Field(
        default=0,
        ge=0,
        description=(
            "Row offset into the filtered result set. Use this to page through "
            "results – e.g. offset=5 skips the first 5 matching rows."
        ),
    )


class IntentDistributionInput(BaseModel):
    """Input for computing intent distribution within a category."""

    category: Optional[str] = Field(
        default=None,
        description=(
            "Category to analyse. If omitted, computes the distribution across "
            "all rows."
        ),
    )
    top_n: int = Field(
        default=10,
        ge=1,
        le=50,
        description="How many top intents to return.",
    )


class SummariseResponsesInput(BaseModel):
    """Input for summarising agent responses."""

    category: Optional[str] = Field(
        default=None,
        description="Restrict the sample to rows in this category.",
    )
    intent: Optional[str] = Field(
        default=None,
        description="Restrict the sample to rows with this intent.",
    )
    sample_size: int = Field(
        default=20,
        ge=5,
        le=100,
        description="Number of rows to include in the summarisation sample.",
    )


class SearchByKeywordInput(BaseModel):
    """Input for keyword search across utterances."""

    keyword: str = Field(
        description="Keyword or phrase to search for in customer utterances (case-insensitive)."
    )
    n: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Maximum number of matching rows to return.",
    )


class GetDatasetSchemaInput(BaseModel):
    """Input schema for get_dataset_schema – no parameters needed."""

    pass


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


# Sentinel strings an LLM may emit for an "empty" optional argument. These must
# be treated as "no filter" rather than as a literal value to match against.
_NULLISH = {"", "null", "none", "nan", "na", "n/a", "all", "any"}


def _clean(value: Optional[str]) -> Optional[str]:
    """Normalise an optional filter argument, mapping nullish strings to None."""
    if value is None:
        return None
    if value.strip().lower() in _NULLISH:
        return None
    return value


def _filter_df(
    df: pd.DataFrame,
    category: Optional[str],
    intent: Optional[str],
) -> pd.DataFrame:
    """Return a filtered copy of *df* based on optional category / intent."""
    category = _clean(category)
    intent = _clean(intent)
    if category:
        df = df[df["category"].str.lower() == category.lower()]
    if intent:
        df = df[df["intent"].str.lower() == intent.lower()]
    return df


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


@tool("list_categories", args_schema=ListCategoriesInput)
def list_categories() -> str:
    """
    Return all unique category labels present in the dataset, together with
    how many rows belong to each.  Use this tool first when the user asks
    what topics or categories exist in the dataset.
    """
    df = get_df()
    counts = df["category"].value_counts().to_dict()
    result = {cat: int(cnt) for cat, cnt in counts.items()}
    return json.dumps(result, indent=2)


@tool("count_rows", args_schema=CountRowsInput)
def count_rows(
    category: Optional[str] = None,
    intent: Optional[str] = None,
) -> str:
    """
    Count how many rows match optional category and/or intent filters.
    Returns an integer count.  Use this when the user asks 'how many …'
    questions about the dataset, e.g. 'how many refund requests?'.
    """
    df = get_df()
    category = _clean(category)
    intent = _clean(intent)
    filtered = _filter_df(df, category, intent)
    total = len(filtered)
    description = "all rows"
    if category and intent:
        description = f"category='{category}', intent='{intent}'"
    elif category:
        description = f"category='{category}'"
    elif intent:
        description = f"intent='{intent}'"
    return json.dumps({"count": total, "filter": description})


@tool("show_examples", args_schema=ShowExamplesInput)
def show_examples(
    n: int = 5,
    category: Optional[str] = None,
    intent: Optional[str] = None,
    offset: int = 0,
) -> str:
    """
    Return *n* example rows from the dataset, optionally filtered by category
    and/or intent.  Use *offset* to page through results (e.g. 'show 3 more'
    means increase offset by the previous n).  Each row includes the customer
    utterance (instruction), the agent response (response), the category, and
    the intent.
    """
    df = get_df()
    filtered = _filter_df(df, category, intent).reset_index(drop=True)
    if offset >= len(filtered):
        return json.dumps(
            {"error": f"Offset {offset} exceeds available rows ({len(filtered)})."}
        )
    page = filtered.iloc[offset : offset + n]
    cols = [c for c in ["instruction", "response", "category", "intent"] if c in page.columns]
    records = page[cols].to_dict(orient="records")
    return json.dumps(
        {
            "total_matching": len(filtered),
            "offset": offset,
            "returned": len(records),
            "examples": records,
        },
        indent=2,
    )


@tool("intent_distribution", args_schema=IntentDistributionInput)
def intent_distribution(
    category: Optional[str] = None,
    top_n: int = 10,
) -> str:
    """
    Compute the distribution (count and percentage) of intent labels,
    optionally restricted to a single category.  Returns the top *top_n*
    intents sorted by frequency.  Use this when the user asks about the
    breakdown or distribution of intents, e.g. 'what intents exist in ACCOUNT?'
    """
    df = get_df()
    category = _clean(category)
    filtered = _filter_df(df, category, None)
    if filtered.empty:
        return json.dumps({"error": "No rows match the given category."})
    counts = filtered["intent"].value_counts().head(top_n)
    total = len(filtered)
    distribution = [
        {"intent": intent, "count": int(cnt), "pct": round(100 * cnt / total, 1)}
        for intent, cnt in counts.items()
    ]
    return json.dumps(
        {
            "category": category or "ALL",
            "total_rows": total,
            "top_intents": distribution,
        },
        indent=2,
    )


@tool("get_agent_responses_sample", args_schema=SummariseResponsesInput)
def get_agent_responses_sample(
    category: Optional[str] = None,
    intent: Optional[str] = None,
    sample_size: int = 20,
) -> str:
    """
    Retrieve a representative sample of agent responses for a given category
    and/or intent.  Use this tool when you need to analyse or summarise how
    agents respond to particular request types.  Returns the response texts
    so that the LLM can synthesise a summary.
    """
    df = get_df()
    category = _clean(category)
    intent = _clean(intent)
    filtered = _filter_df(df, category, intent)
    if filtered.empty:
        return json.dumps({"error": "No rows match the given filters."})
    sample = filtered.sample(min(sample_size, len(filtered)), random_state=42)
    responses = sample["response"].tolist()
    return json.dumps(
        {
            "category": category or "ALL",
            "intent": intent or "ALL",
            "sample_size": len(responses),
            "responses": responses,
        },
        indent=2,
    )


@tool("search_by_keyword", args_schema=SearchByKeywordInput)
def search_by_keyword(keyword: str, n: int = 5) -> str:
    """
    Search for rows whose customer utterance (instruction) contains the given
    keyword or phrase (case-insensitive).  Returns up to *n* matching rows
    with their category and intent labels.  Use this when the user describes
    what they are looking for in natural language, e.g. 'show me examples of
    people wanting their money back'.
    """
    df = get_df()
    mask = df["instruction"].str.contains(keyword, case=False, na=False)
    matches = df[mask].head(n)
    if matches.empty:
        return json.dumps({"message": f"No rows containing '{keyword}' found."})
    cols = [c for c in ["instruction", "response", "category", "intent"] if c in matches.columns]
    return json.dumps(
        {
            "keyword": keyword,
            "total_matches_shown": len(matches),
            "examples": matches[cols].to_dict(orient="records"),
        },
        indent=2,
    )


@tool("get_dataset_schema", args_schema=GetDatasetSchemaInput)
def get_dataset_schema() -> str:
    """
    Return the column names, data types, and a small sample of values for
    each column in the dataset.  Use this tool at the start of a session or
    whenever you need to understand the structure of the data before choosing
    other tools.
    """
    df = get_df()
    schema: dict[str, Any] = {}
    for col in df.columns:
        sample_vals = df[col].dropna().unique()[:5].tolist()
        schema[col] = {
            "dtype": str(df[col].dtype),
            "n_unique": int(df[col].nunique()),
            "sample_values": [str(v) for v in sample_vals],
        }
    return json.dumps({"n_rows": len(df), "columns": schema}, indent=2)


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

ALL_TOOLS = [
    list_categories,
    count_rows,
    show_examples,
    intent_distribution,
    get_agent_responses_sample,
    search_by_keyword,
    get_dataset_schema,
]
