# Assignment 3 – Customer Service Data Analyst Agent

**Due:** 29 May 2026 | **Total:** 100 pts + 20 bonus pts

---

## Overview

Build a **LangGraph ReAct agent** that answers user questions about the [Bitext Customer Service Tagged Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset). The agent must handle three query types, maintain memory across sessions, and expose tools via an MCP server.

---

## Dataset

- **Source:** Bitext – Customer Service Tagged Training Dataset (linked above)
- Synthetic customer support queries paired with agent responses
- Originally for fine-tuning; used here as a data analysis target
- **Familiarize yourself with the columns and structure before building**

---

## Deliverables Checklist

- [ ] GitHub repo (public or grader-accessible), named with both students' full names
- [ ] `requirements.txt` or `pyproject.toml` with pinned version numbers
- [ ] `README.md` (see README requirements below)
- [ ] Working CLI (`python main.py`)
- [ ] LangGraph ReAct agent with query router
- [ ] Persistent conversation memory (SQLite or Postgres)
- [ ] Persistent user profile
- [ ] FastMCP server exposing ≥ 3 tools

---

## README Requirements

Your README must allow a grader to go from clone → running agent in under 5 minutes. Include:

1. **Setup steps** – environment, dependencies, any required env vars (API keys, etc.)
2. **How to run the CLI** – exact command(s)
3. **MCP connection guide** – how to start the MCP server and call one of its tools from a client
4. **Architecture overview:**
   - Which Nebius Token Factory model(s) you chose and **why**
   - If you use different models for different roles (router vs. generator), explain that
   - What tools you defined and what each does

> ⚠️ Only **Nebius Token Factory** models are allowed for LLM calls.

---

## Task 1 – Build the Initial Agent (50 pts)

### Query Types the Agent Must Handle

| Type | Examples |
|------|---------|
| **Structured** – concrete, data-driven answers | "What categories exist?" / "How many refund requests?" / "Show me 3 SHIPPING examples" / "Intent distribution in ACCOUNT?" |
| **Unstructured** – open-ended, require summarization | "Summarize the FEEDBACK category" / "How do agents typically respond to cancellation requests?" |
| **Out-of-scope** – unrelated to the dataset | "Who won the 2024 Champions League?" / "Write me a poem about customer service" |

> Out-of-scope queries must be **politely declined**. The agent must not answer them from the LLM's general knowledge.

---

### Requirements

#### 1. Max Iterations
- Set a hard cap of **10–15 iterations** on the agent loop
- If the cap is hit without a final answer, return a **graceful fallback message** (no infinite loops)

#### 2. Query Router
- Implement a **dedicated router node** in the LangGraph graph
- Runs **before** tool selection
- Classifies the query as: `structured` | `unstructured` | `out-of-scope`
- Out-of-scope → decline immediately, do not invoke tools

#### 3. Tools
- Define a set of tools the agent can call
- Each tool **must have:**
  - A clear, descriptive name
  - A description good enough that the LLM knows exactly when to use it
  - A **Pydantic input schema** defining all parameters
  - (Good practice) typed return values
- Keep the tool set small and well-described — quality over quantity

> "A few well-designed tools beat many poorly described ones." – T. Braude

#### 4. Multi-Step Reasoning
- The agent must chain tools to answer compound queries
- Example chain:
  ```
  "How many refund requests did we get?"
    → filter_by_intent("get_refund")
    → count_rows()
  ```

#### 5. CLI Interface
- Entry point: `python main.py`
- Drops into an **interactive conversation loop**
- Prints **reasoning steps** (tool calls + observations), not just the final answer

### Grading Breakdown (50 pts)

| Component | Points |
|-----------|--------|
| Query router | 15 |
| Tools with clear descriptions and Pydantic schemas | 15 |
| Multi-step reasoning | 10 |
| CLI with reasoning output | 5 |
| Max iterations fallback | 5 |

### Test Queries

Use these to verify your agent. Think about what each one is actually testing:

```
"What categories exist in the dataset?"
"How many refund requests did we get?"
"Show me 5 examples of the SHIPPING category."
"Summarize how agents respond to complaint intents."
"Show me examples of people wanting their money back."
"What is the distribution of intents in the ACCOUNT category?"
"What's the best CRM software for handling complaints?"   ← out-of-scope
"Who is the president of France?"                         ← out-of-scope
```

---

## Task 2 – Memory (30 pts)

### 2a. Conversation Memory / Episodic (20 pts)

The agent must remember conversation history **across turns and across restarts**.

1. Use **LangGraph checkpoints** to persist conversation state
2. Support a `--session` argument:
   ```bash
   python main.py --session my_session
   ```
   The same session ID must restore the exact same conversation after a restart
3. Must handle follow-up queries referencing earlier turns:
   - `"Show me 3 examples from REFUND"` → `"Show me 3 more"`
   - `"How many complaints?"` → `"What about refunds?"` → `"What is the total count of the last two?"`

**Storage:** `MemorySaver` is in-memory only — use **`SqliteSaver`** or **`PostgresSaver`** for persistence that survives restarts.

### 2b. User Profile (10 pts)

Maintain a **persistent per-user profile**, stored separately from conversation history.

1. Captures distilled facts: user name, frequently asked topics, stated preferences
   - This is **not** a replay of messages — it is a semantic summary
2. Must answer: `"What do you remember about me?"`
3. Must update naturally as new information surfaces in conversation
4. Must persist across restarts (via checkpointer, a `context.md` file per user, or another approach)

Implementation options:
- Summary node in the graph that rewrites the profile after each turn
- Per-user `context.md` file read at session start and updated at session end
- Custom store alongside the checkpointer

---

## Task 3 – MCP Server (20 pts)

1. Build an MCP server using **[FastMCP](https://github.com/jlowin/fastmcp)**
2. Expose **at least 3** of your agent tools as MCP tools
3. In your README, include a section showing:
   - How to **start the MCP server**
   - How to **connect a client** and call one of its tools (with a code snippet or command)

---

## Bonus A – Streamlit UI (+10 pts)

Wrap the CLI agent in a **Streamlit chat app**.

1. Chat interface where the user types questions and sees responses
2. Display reasoning steps (tool calls + results), not just the final answer
3. Sidebar **session ID input** so users can switch or resume sessions

---

## Bonus B – Query Recommender (+10 pts)

When the user asks `"What should I query next?"` (or similar):

1. Agent reviews conversation history + user profile
2. Suggests a relevant follow-up query — **does not execute it yet**
3. User can refine the suggestion through dialogue
4. Agent executes only after explicit user confirmation

**Example flow:**
```
User:  "What should I query next?"
Agent: "Based on your interest in refund data, you might want to see the
        distribution of intents in the REFUND category."
User:  "I'd rather see examples instead."
Agent: "Then I'd suggest: show 5 examples from the REFUND category.
        Should I go ahead?"
User:  "Yes, do it."
Agent: [executes show_examples(n=5, category='REFUND') and displays results]
```

---

## Code Quality Standards

- Meaningful variable and function names
- **Type hints** on all function signatures
- **Docstrings** on all public functions
- Clean, readable structure (separate files for agent, tools, memory, MCP server, CLI)

---

## Debugging Tips

- Use **[LangGraph Studio](https://github.com/langchain-ai/langgraph-studio)** to visually trace and debug your graph (free)
- Or enable verbose logging to print every tool call, observation, and reasoning step to the console

---

## Suggested Project Structure

```
repo-firstname1-lastname1-firstname2-lastname2/
├── main.py              # CLI entry point
├── agent.py             # LangGraph graph definition
├── tools.py             # Tool definitions with Pydantic schemas
├── memory.py            # Checkpointer + user profile logic
├── mcp_server.py        # FastMCP server
├── data/                # Dataset file(s)
├── requirements.txt
└── README.md
```
