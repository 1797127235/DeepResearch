# Deep Research

A streamlined, open-source deep research agent built with **LangGraph**.

Supports multiple LLM providers, multiple search backends, parallel sub-agent
research, and MCP tool integration.

## Architecture

```
Main Graph
├── clarify_with_user         — ask clarifying questions if needed
├── write_research_brief      — transform user input into a research brief
├── research_supervisor       — supervisor subgraph
│   ├── supervisor                — plan & delegate research topics
│   └── supervisor_tools          — execute delegation (parallel researchers)
│       └── researcher_subgraph   — N parallel instances
│           ├── researcher            — call search tools
│           ├── researcher_tools      — execute tool calls
│           └── compress_research     — compress findings
└── final_report_generation   — synthesize all findings into a report
```

## Quick Start

### 1. Clone & set up

```bash
cd E:\MyHub\DeepResearch

# Create virtual environment
uv venv
.venv\Scripts\activate

# Install dependencies
uv pip install -e .
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

### 3. Run with LangGraph Studio

```bash
uvx --refresh --from "langgraph-cli[inmem]" --with-editable . --python 3.11 langgraph dev --allow-blocking
```

Then open the Studio UI at `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`.

## Configuration

All settings are configurable via `.env`, LangGraph Studio UI, or directly in
`src/deep_research/configuration.py`.

### Models

| Setting | Default | Purpose |
|---------|---------|---------|
| `research_model` | `openai:gpt-4.1` | Drives supervisor & researcher |
| `summarization_model` | `openai:gpt-4.1-mini` | Summarizes search results |
| `compression_model` | `openai:gpt-4.1` | Compresses researcher findings |
| `final_report_model` | `openai:gpt-4.1` | Writes the final report |

### Search

| Setting | Default | Options |
|---------|---------|---------|
| `search_api` | `tavily` | `tavily`, `openai`, `anthropic`, `none` |

### Research Budget

| Setting | Default | Description |
|---------|---------|-------------|
| `max_concurrent_research_units` | 5 | Parallel sub-agents per iteration |
| `max_researcher_iterations` | 6 | Max supervisor iterations |
| `max_react_tool_calls` | 10 | Max tool calls per researcher |

## MCP Integration

Add an MCP server in the LangGraph Studio configuration:

```json
{
  "mcp_config": {
    "url": "https://your-mcp-server.com",
    "tools": ["tool_name_1", "tool_name_2"]
  },
  "mcp_prompt": "Additional instructions for the agent about MCP tools."
}
```

## Project Structure

```
src/deep_research/
├── __init__.py
├── configuration.py   — all configurable settings
├── state.py           — state definitions & structured outputs
├── prompts.py         — system prompts & templates
├── tools.py           — search tools, think_tool, MCP loader
├── utils.py           — helpers (API keys, token limits, etc.)
└── graph.py           — main LangGraph implementation (entry point)
```

## Using Multiple Model Providers

Set the model prefix in configuration:

| Provider | Example |
|----------|---------|
| OpenAI | `openai:gpt-4.1` |
| Anthropic | `anthropic:claude-sonnet-4-20250514` |
| Google | `google:gemini-2.0-flash` |

Ensure the corresponding API key is set in `.env`.
