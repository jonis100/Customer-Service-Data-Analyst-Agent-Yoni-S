"""
LangGraph ReAct agent for the Customer Service Data Analyst.

Graph structure
---------------
  START
    │
    ▼
  router          ← classifies query as structured | unstructured | out-of-scope
    │
    ├─ out-of-scope ──► decline_node ──► END
    │
    └─ structured / unstructured ──► agent_node ──►(tool calls)──► tools_node
                                        ▲                               │
                                        └───────────────────────────────┘
                                        (loop until answer or max iters)
"""

from __future__ import annotations

import json
import os
from typing import Annotated, Any, Literal, Optional, Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from memory import load_profile, profile_to_context_string, update_profile_from_turn
from tools import ALL_TOOLS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NEBIUS_BASE_URL = "https://api.studio.nebius.com/v1/"
NEBIUS_API_KEY = os.getenv("NEBIUS_API_KEY", "")

ROUTER_MODEL = os.getenv("ROUTER_MODEL", "meta-llama/Llama-3.3-70B-Instruct")
AGENT_MODEL = os.getenv("AGENT_MODEL", "meta-llama/Llama-3.3-70B-Instruct")

MAX_ITERATIONS = int(os.getenv("MAX_ITERATIONS", "12"))

# ---------------------------------------------------------------------------
# LLM clients
# ---------------------------------------------------------------------------


def _make_llm(model: str, **kwargs: Any) -> ChatOpenAI:
    """Instantiate a ChatOpenAI client pointing at the Nebius Token Factory."""
    return ChatOpenAI(
        model=model,
        base_url=NEBIUS_BASE_URL,
        api_key=NEBIUS_API_KEY,
        **kwargs,
    )


router_llm = _make_llm(ROUTER_MODEL, temperature=0)

# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------


class AgentState(TypedDict):
    """Shared state threaded through every node in the graph."""

    messages: Annotated[Sequence[BaseMessage], add_messages]
    query_type: Optional[Literal["structured", "unstructured", "out-of-scope"]]
    iteration_count: int
    session_id: str
    user_id: str


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

ROUTER_SYSTEM = """\
You are a query classifier for a customer-service dataset analysis tool.

Classify the LAST user message into exactly one of these three categories:

1. structured   – concrete, data-driven questions the agent can answer by
                  querying the dataset (counts, examples, distributions, schema).
                  Examples: "How many refund requests?", "What categories exist?",
                  "Show me 5 SHIPPING examples", "Intent distribution in ACCOUNT".

2. unstructured – open-ended questions requiring summarisation or synthesis of
                  dataset content. Anything asking to "summarise", "describe",
                  "characterise", or explain patterns/themes belongs here, even
                  when a specific category or intent is named.
                  Examples: "Summarise the FEEDBACK category",
                  "Summarise how agents respond to complaints",
                  "What patterns do you see in FEEDBACK responses?".

3. out-of-scope – questions unrelated to the Bitext customer-service dataset.
                  Examples: "Who won the Champions League?", "Write me a poem",
                  "What is the capital of France?".

Reply with ONLY one word: structured, unstructured, or out-of-scope.
"""

AGENT_SYSTEM = """\
You are a helpful data analyst specialising in the Bitext Customer Service
Tagged Training Dataset.  The dataset contains synthetic customer-support
conversations with 'instruction' (customer utterance), 'response' (agent reply),
'category', and 'intent' columns.

Your job is to answer the user's question by choosing the right tools and
chaining them when necessary.  Think step-by-step before acting.

Rules:
- Always use tools to get data – never invent numbers or examples.
- For 'show me more' requests, increase the offset parameter.
- If the user asks what you remember about them, summarise the profile context
  provided at the top of this conversation.
- Be concise but complete.

{profile_context}
"""

# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def router_node(state: AgentState) -> dict:
    """Classify the latest user message and set query_type."""
    messages = state["messages"]
    # Grab only the last human message for classification
    last_human = next(
        (m for m in reversed(messages) if isinstance(m, HumanMessage)), None
    )
    if last_human is None:
        return {"query_type": "out-of-scope", "iteration_count": 0}

    response = router_llm.invoke(
        [SystemMessage(content=ROUTER_SYSTEM), HumanMessage(content=last_human.content)]
    )
    raw = response.content.strip().lower()
    # Order matters: "unstructured" contains "structured" as a substring, so the
    # unstructured check must come first, and the explicit out-of-scope check
    # must precede both to avoid the same trap.
    if "out-of-scope" in raw or "out of scope" in raw:
        qtype: Literal["structured", "unstructured", "out-of-scope"] = "out-of-scope"
    elif "unstructured" in raw:
        qtype = "unstructured"
    elif "structured" in raw:
        qtype = "structured"
    else:
        qtype = "out-of-scope"

    return {"query_type": qtype, "iteration_count": 0}


def decline_node(state: AgentState) -> dict:
    """Return a polite refusal for out-of-scope queries."""
    msg = AIMessage(
        content=(
            "I'm sorry, but that question is outside my scope.  I can only help "
            "you analyse the Bitext Customer Service Tagged Training Dataset – for "
            "example, by counting intents, showing examples, or summarising agent "
            "response patterns.  Feel free to ask me something about that dataset!"
        )
    )
    return {"messages": [msg]}


def _make_agent_node(bound_llm: Any):
    """Build the ReAct agent node, closing over an LLM already bound to tools."""

    def agent_node(state: AgentState) -> dict:
        """Main ReAct agent node – calls the LLM and may emit tool calls."""
        profile = load_profile(state["user_id"])
        profile_ctx = profile_to_context_string(profile)
        system_prompt = AGENT_SYSTEM.format(
            profile_context=(
                f"\n## User profile\n{profile_ctx}" if profile_ctx.strip() else ""
            )
        )

        messages = [SystemMessage(content=system_prompt)] + list(state["messages"])
        response = bound_llm.invoke(messages)

        iteration = state.get("iteration_count", 0) + 1

        # If max iterations reached and agent is still calling tools, force stop
        if iteration >= MAX_ITERATIONS and response.tool_calls:
            forced_stop = AIMessage(
                content=(
                    "I've reached the maximum number of reasoning steps without "
                    "arriving at a complete answer.  Based on what I've gathered so "
                    "far, here's my best summary:\n\n"
                    + (response.content or "I was unable to fully answer your question.")
                )
            )
            return {"messages": [forced_stop], "iteration_count": iteration}

        return {"messages": [response], "iteration_count": iteration}

    return agent_node


def profile_update_node(state: AgentState) -> dict:
    """After each full turn, update the persistent user profile."""
    messages = state["messages"]
    user_id = state["user_id"]

    last_human = next(
        (m.content for m in reversed(messages) if isinstance(m, HumanMessage)), ""
    )
    last_ai = next(
        (m.content for m in reversed(messages) if isinstance(m, AIMessage)), ""
    )
    if last_human and last_ai:
        update_profile_from_turn(user_id, last_human, last_ai or "")
    return {}


# ---------------------------------------------------------------------------
# Routing functions (edges)
# ---------------------------------------------------------------------------


def route_after_router(state: AgentState) -> Literal["decline", "agent"]:
    if state.get("query_type") == "out-of-scope":
        return "decline"
    return "agent"


def route_after_agent(
    state: AgentState,
) -> Literal["tools", "profile_update"]:
    """Continue to tools if there are pending tool calls, else finish."""
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return "profile_update"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def build_graph(checkpointer=None, tools: Optional[Sequence[Any]] = None) -> Any:
    """
    Build and compile the LangGraph agent graph.

    Args:
        checkpointer: Optional LangGraph checkpointer for persistent memory.
        tools:        Tools to expose to the agent. Defaults to the in-process
                      ``ALL_TOOLS``; pass MCP-loaded tools to run against a
                      remote FastMCP server instead.
    """
    agent_tools = list(tools) if tools is not None else ALL_TOOLS
    bound_llm = _make_llm(AGENT_MODEL, temperature=0).bind_tools(agent_tools)

    builder = StateGraph(AgentState)

    # Nodes
    builder.add_node("router", router_node)
    builder.add_node("decline", decline_node)
    builder.add_node("agent", _make_agent_node(bound_llm))
    builder.add_node("tools", ToolNode(agent_tools))
    builder.add_node("profile_update", profile_update_node)

    # Edges
    builder.add_edge(START, "router")
    builder.add_conditional_edges(
        "router",
        route_after_router,
        {"decline": "decline", "agent": "agent"},
    )
    builder.add_edge("decline", "profile_update")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "profile_update": "profile_update"},
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("profile_update", END)

    return builder.compile(checkpointer=checkpointer)
