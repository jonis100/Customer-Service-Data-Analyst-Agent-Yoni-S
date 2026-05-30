"""
Memory utilities for the Customer Service Data Analyst Agent.

Provides:
- SQLite-backed LangGraph checkpointer (conversation memory across restarts)
- Per-user profile stored as a JSON file (semantic summary of user facts)
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Optional

import aiosqlite
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


# ---------------------------------------------------------------------------
# Conversation memory (LangGraph checkpointer)
# ---------------------------------------------------------------------------

DB_PATH = os.getenv("CHECKPOINTER_DB", "memory/checkpoints.db")


def get_checkpointer() -> SqliteSaver:
    """
    Return a SqliteSaver checkpointer backed by a local SQLite database.
    The database is created automatically if it does not exist.
    """
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    # from_conn_string() returns a context manager, not a saver instance; build
    # the connection directly so the returned SqliteSaver lives for the caller's
    # lifetime. check_same_thread=False allows reuse across threads (Streamlit).
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    return SqliteSaver(conn)


async def get_async_checkpointer() -> AsyncSqliteSaver:
    """
    Return an AsyncSqliteSaver backed by a local SQLite database, suitable for
    use with `graph.astream` / `graph.ainvoke`. Caller is responsible for the
    connection lifetime (it stays open until process exit).
    """
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(DB_PATH, check_same_thread=False)
    saver = AsyncSqliteSaver(conn)
    await saver.setup()
    return saver


# ---------------------------------------------------------------------------
# User profile
# ---------------------------------------------------------------------------

PROFILE_DIR = Path(os.getenv("PROFILE_DIR", "memory/profiles"))


def _profile_path(user_id: str) -> Path:
    """Return the file path for *user_id*'s profile."""
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    return PROFILE_DIR / f"{user_id}.json"


def load_profile(user_id: str) -> dict:
    """
    Load the persistent profile for *user_id*.
    Returns an empty default profile if none exists yet.
    """
    path = _profile_path(user_id)
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    return {
        "user_id": user_id,
        "name": None,
        "preferences": [],
        "frequent_topics": [],
        "notes": "",
    }


def save_profile(user_id: str, profile: dict) -> None:
    """Persist *profile* to disk for *user_id*."""
    path = _profile_path(user_id)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(profile, fh, indent=2)


def profile_to_context_string(profile: dict) -> str:
    """Format *profile* as a compact context string for injection into prompts."""
    lines = [f"User ID: {profile.get('user_id', 'unknown')}"]
    if profile.get("name"):
        lines.append(f"Name: {profile['name']}")
    if profile.get("frequent_topics"):
        lines.append(f"Frequently asked topics: {', '.join(profile['frequent_topics'])}")
    if profile.get("preferences"):
        lines.append(f"Stated preferences: {', '.join(profile['preferences'])}")
    if profile.get("notes"):
        lines.append(f"Notes: {profile['notes']}")
    return "\n".join(lines)


def update_profile_from_turn(
    user_id: str,
    user_message: str,
    assistant_message: str,
) -> None:
    """
    Lightweight heuristic update of the user profile after each conversation turn.
    A more sophisticated approach would call an LLM summariser node; this is a
    deterministic fallback that keeps the profile fresh without extra API calls.
    """
    profile = load_profile(user_id)

    # Extract potential name mentions ("my name is …", "I'm …")
    import re
    name_match = re.search(
        r"(?:my name is|i(?:'m| am))\s+([A-Z][a-z]+)", user_message, re.IGNORECASE
    )
    if name_match and not profile.get("name"):
        profile["name"] = name_match.group(1)

    # Track frequently mentioned topics (categories / intents the user cares about)
    known_topics = [
        "refund", "shipping", "account", "order", "complaint", "cancellation",
        "feedback", "billing", "payment", "delivery", "return",
    ]
    for topic in known_topics:
        if topic in user_message.lower() and topic not in profile["frequent_topics"]:
            profile["frequent_topics"].append(topic)

    save_profile(user_id, profile)
