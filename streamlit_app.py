"""
Bonus A – Streamlit chat interface for the Customer Service Data Analyst Agent.

Run with:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="CS Data Analyst Agent",
    page_icon="🤖",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar – session / user config
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Session Settings")
    session_id = st.text_input("Session ID", value="streamlit_default")
    user_id = st.text_input("User ID", value="streamlit_user")
    dataset_path = st.text_input("Dataset path", value="data/customer_support.parquet")

    st.markdown("---")
    st.markdown(
        "**How to use:**\n"
        "- Enter a session ID to resume a previous conversation\n"
        "- Change the user ID to switch profiles\n"
        "- Type your question in the chat box below"
    )

    if st.button("🗑️ Clear chat display"):
        st.session_state.display_messages = []
        st.rerun()

# ---------------------------------------------------------------------------
# Bootstrap dataset + imports (cached so they run once per session)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading dataset and agent…")
def _bootstrap(dataset: str):
    """Load dataset and build the agent graph (cached across reruns)."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    if not os.getenv("NEBIUS_API_KEY"):
        return None, "NEBIUS_API_KEY is not set. Please export it and restart."

    if not Path(dataset).exists():
        try:
            from datasets import load_dataset as hf_load
            ds = hf_load("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
            df = ds["train"].to_pandas()
            Path(dataset).parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(dataset, index=False)
        except Exception as exc:
            return None, f"Failed to download dataset: {exc}"

    from tools import load_dataset
    from memory import get_checkpointer
    from agent import build_graph

    load_dataset(dataset)
    checkpointer = get_checkpointer()
    graph = build_graph(checkpointer=checkpointer)
    return graph, None


graph, error = _bootstrap(dataset_path)

# ---------------------------------------------------------------------------
# Display-message state (separate from LangGraph state)
# ---------------------------------------------------------------------------
if "display_messages" not in st.session_state:
    st.session_state.display_messages = []

# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.title("🤖 Customer Service Data Analyst")
st.caption(
    "Powered by LangGraph + Nebius Token Factory | "
    f"Session: **{session_id}** | User: **{user_id}**"
)

if error:
    st.error(error)
    st.stop()

# Render chat history
for entry in st.session_state.display_messages:
    role = entry["role"]
    content = entry["content"]
    kind = entry.get("kind", "message")

    if role == "user":
        with st.chat_message("user"):
            st.markdown(content)
    elif role == "assistant":
        with st.chat_message("assistant"):
            st.markdown(content)
    elif role == "reasoning":
        with st.expander(f"🔍 Reasoning step: {kind}", expanded=False):
            st.code(content, language="json" if kind == "observation" else "text")

# Chat input
user_input = st.chat_input("Ask something about the dataset…")

if user_input:
    # Show user message immediately
    st.session_state.display_messages.append(
        {"role": "user", "content": user_input}
    )
    with st.chat_message("user"):
        st.markdown(user_input)

    config = {"configurable": {"thread_id": session_id}}
    final_answer = ""

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("*Thinking…*")

        try:
            for chunk in graph.stream(
                {
                    "messages": [HumanMessage(content=user_input)],
                    "session_id": session_id,
                    "user_id": user_id,
                    "query_type": None,
                    "iteration_count": 0,
                },
                config=config,
                stream_mode="updates",
            ):
                for node_name, node_output in chunk.items():
                    if node_name == "router":
                        qtype = node_output.get("query_type", "?")
                        st.session_state.display_messages.append(
                            {"role": "reasoning", "kind": f"router → {qtype}", "content": qtype}
                        )

                    elif node_name in ("agent", "decline"):
                        for msg in node_output.get("messages", []):
                            if isinstance(msg, AIMessage):
                                if msg.tool_calls:
                                    for tc in msg.tool_calls:
                                        step_txt = (
                                            f"Tool: {tc['name']}\n"
                                            f"Args: {json.dumps(tc.get('args', {}), indent=2)}"
                                        )
                                        st.session_state.display_messages.append(
                                            {"role": "reasoning", "kind": "tool_call", "content": step_txt}
                                        )
                                elif msg.content:
                                    final_answer = msg.content

                    elif node_name == "tools":
                        for msg in node_output.get("messages", []):
                            if isinstance(msg, ToolMessage):
                                try:
                                    obs = json.dumps(json.loads(msg.content), indent=2)
                                except Exception:
                                    obs = str(msg.content)
                                st.session_state.display_messages.append(
                                    {"role": "reasoning", "kind": "observation", "content": obs[:1000]}
                                )

        except Exception as exc:
            final_answer = f"⚠️ Agent error: {exc}"

        placeholder.markdown(final_answer or "*(No response generated)*")

    if final_answer:
        st.session_state.display_messages.append(
            {"role": "assistant", "content": final_answer}
        )

    st.rerun()
