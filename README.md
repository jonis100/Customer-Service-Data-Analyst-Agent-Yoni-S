# Customer Service Data Analyst Agent

A **LangGraph ReAct agent** that answers questions about the [Bitext Customer Service Tagged Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) — with persistent memory, an MCP server, and an optional Streamlit UI.

---

## Quick Start

### 1. Clone & install

```bash
git clone https://github.com/jonis100/Customer-Service-Data-Analyst-Agent-Yoni-Shieber.git
cd Customer-Service-Data-Analyst-Agent-Yoni-Shieber

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Set your API key

Only **Nebius Token Factory** models are used. Export your key:

```bash
export NEBIUS_API_KEY=<your_nebius_key>
```

Or create a `.env` file in the project root. A template is provided — copy it and fill in your key:

```bash
cp .env.example .env
# then edit .env and set NEBIUS_API_KEY=<your_nebius_key>
```

### 3. Run the CLI

```bash
python main.py
```

The dataset is downloaded automatically from HuggingFace on first run (~30 s).

---

## CLI Usage

```bash
# Default session
python main.py

# Named session (persists across restarts)
python main.py --session my_session

# Named session + user profile
python main.py --session my_session --user alice

# Custom dataset path
python main.py --dataset data/my_custom_file.parquet
```

The CLI prints every **reasoning step** (router decision, tool calls, observations) before showing the final answer.

---

## MCP Server

The MCP code lives in the `mcp_service/` package:

- `mcp_service/server.py` — FastMCP server that exposes the agent tools over HTTP
- `mcp_service/client.py` — helper that loads those tools into the LangGraph agent

### Start the server

```bash
python -m mcp_service.server
# → Listening on http://localhost:8000/mcp
```

Set a custom port:

```bash
MCP_PORT=9000 python -m mcp_service.server
```

### Drive the agent through the server

With the server running, start the CLI with `--mcp` so the agent consumes its
tools from the MCP server instead of importing them in-process:

```bash
python main.py --mcp
# or, against a non-default URL:
python main.py --mcp --mcp-url http://localhost:9000/mcp
```

### Connect a raw MCP client

**Python (async)**:

```python
from fastmcp import Client
import asyncio

async def main():
    async with Client("http://localhost:8000/mcp") as client:

        # List all categories with row counts
        categories = await client.call_tool("mcp_list_categories", {})
        print(categories)

        # Count refund intents
        count = await client.call_tool(
            "mcp_count_rows",
            {"intent": "get_refund"}
        )
        print(count)

        # Show 5 examples from SHIPPING
        examples = await client.call_tool(
            "mcp_show_examples",
            {"n": 5, "category": "SHIPPING"}
        )
        print(examples)

asyncio.run(main())
```

### Available MCP tools

| Tool                      | Description                        |
| ------------------------- | ---------------------------------- |
| `mcp_list_categories`     | All categories + row counts        |
| `mcp_count_rows`          | Count rows by category / intent    |
| `mcp_show_examples`       | Fetch pageable example rows        |
| `mcp_intent_distribution` | Intent frequency breakdown         |
| `mcp_search_by_keyword`   | Keyword search over utterances     |
| `mcp_get_dataset_schema`  | Column names, types, sample values |

---

## Bonus: Streamlit UI

```bash
streamlit run streamlit_app.py
```

- Chat interface with reasoning steps in collapsible expanders
- Sidebar session ID + user ID inputs for switching / resuming sessions

---

## Architecture Overview

### Models (Nebius Token Factory only)

| Role                  | Model                               | Reason                                                                                                         |
| --------------------- | ----------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| **Router**            | `Qwen/Qwen3-30B-A3B-Instruct-2507`  | MoE with ~3B active params per token — fast/cheap on the hot path, accurate enough for one-word classification |
| **Agent / Generator** | `meta-llama/Llama-3.3-70B-Instruct` | Multi-step tool chaining and rich summarisation need a larger, more capable model                              |

Using a small model for routing keeps latency and cost low on the hot path, while the heavier model handles complex reasoning.

Override models via environment variables:

```bash
export ROUTER_MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507
export AGENT_MODEL=meta-llama/Llama-3.3-70B-Instruct
```

### Graph structure

```
START
  │
  ▼
router          ← classifies: structured | unstructured | out-of-scope
  │
  ├─ out-of-scope ──► decline_node ──► profile_update ──► END
  │
  └─ structured/unstructured ──► agent_node ──► (tool_calls?) ──► tools_node
                                    ▲                                   │
                                    └───────────────────────────────────┘
                                    (loop ≤ MAX_ITERATIONS=12)
                                    │ (no more tool calls)
                                    ▼
                               profile_update ──► END
```

### Agent tools

| Tool                         | What it does                                                             |
| ---------------------------- | ------------------------------------------------------------------------ |
| `list_categories`            | Returns all unique `category` labels with counts                         |
| `count_rows`                 | Counts rows filtered by category and/or intent                           |
| `show_examples`              | Returns pageable example rows (instruction, response, category, intent)  |
| `intent_distribution`        | Computes frequency distribution of intents, optionally within a category |
| `get_agent_responses_sample` | Returns a sample of agent response texts for summarisation               |
| `search_by_keyword`          | Searches customer utterances for a keyword/phrase                        |
| `get_dataset_schema`         | Returns column names, dtypes, and sample values                          |

### Memory

- **Conversation memory**: `SqliteSaver` at `memory/checkpoints.db` — survives restarts; keyed by `--session` argument.
- **User profile**: JSON file per user at `memory/profiles/<user_id>.json` — tracks name, frequent topics, preferences.

---

## Project Structure

```
.
├── main.py              # CLI entry point
├── agent.py             # LangGraph graph definition + nodes
├── tools.py             # Tool definitions with Pydantic schemas
├── memory.py            # SqliteSaver checkpointer + user profile logic
├── mcp_service/         # FastMCP server + adapter client
│   ├── server.py
│   └── client.py
├── streamlit_app.py     # Bonus A: Streamlit UI
├── data/                # Dataset stored here (auto-downloaded)
├── memory/              # SQLite checkpoint DB + user profiles (auto-created)
├── requirements.txt
└── README.md
```

---

## Test Queries

```
"What categories exist in the dataset?"
"How many refund requests did we get?"
"Show me 5 examples of the SHIPPING category."
"Summarize how agents respond to complaint intents."
"Show me examples of people wanting their money back."
"What is the distribution of intents in the ACCOUNT category?"
"What's the best CRM software for handling complaints?"   ← declined (out-of-scope)
"Who is the president of France?"                         ← declined (out-of-scope)
```

---

## Environment Variables

| Variable          | Default                             | Description                            |
| ----------------- | ----------------------------------- | -------------------------------------- |
| `NEBIUS_API_KEY`  | _(required)_                        | Nebius Token Factory API key           |
| `ROUTER_MODEL`    | `Qwen/Qwen3-30B-A3B-Instruct-2507`  | Model for query routing                |
| `AGENT_MODEL`     | `meta-llama/Llama-3.3-70B-Instruct` | Model for agent reasoning              |
| `MAX_ITERATIONS`  | `12`                                | Hard cap on agent loop iterations      |
| `DATASET_PATH`    | `data/customer_support.parquet`     | Path to dataset file                   |
| `CHECKPOINTER_DB` | `memory/checkpoints.db`             | SQLite DB for conversation state       |
| `PROFILE_DIR`     | `memory/profiles`                   | Directory for user profile JSON files  |
| `MCP_PORT`        | `8000`                              | Port for the FastMCP server            |
| `MCP_SERVER_URL`  | `http://localhost:8000/mcp`         | URL the agent connects to with `--mcp` |
