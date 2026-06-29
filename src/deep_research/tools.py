"""Search tools, reflection tool, and MCP tool loading."""

import asyncio
import logging
from typing import Annotated, List, Literal

from langchain.chat_models import init_chat_model
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import (
    BaseTool,
    InjectedToolArg,
    tool,
)
from langchain_mcp_adapters.client import MultiServerMCPClient
from tavily import AsyncTavilyClient

from deep_research.configuration import Configuration, SearchAPI
from deep_research.state import Summary
from deep_research.utils import summarize_webpage

# ---------------------------------------------------------------------------
# Tavily Search
# ---------------------------------------------------------------------------

TAVILY_SEARCH_DESCRIPTION = (
    "A search engine optimized for comprehensive, accurate, and trusted results. "
    "Useful for answering questions about current events."
)


@tool(TAVILY_SEARCH_DESCRIPTION)
async def tavily_search(
    queries: List[str],
    max_results: Annotated[int, InjectedToolArg] = 5,
    topic: Annotated[Literal["general", "news", "finance"], InjectedToolArg] = "general",
    config: RunnableConfig = None,
) -> str:
    """Search the web via Tavily and return summarized results.

    Args:
        queries: List of search query strings.
        max_results: Max results per query.
        topic: Topic filter — "general", "news", or "finance".
        config: Runtime config (API keys, model settings).

    Returns:
        Formatted string of summarized search results.
    """
    # --- 1. Execute searches ---
    configurable = Configuration.from_runnable_config(config)
    client = AsyncTavilyClient(
        api_key=_get_tavily_key(config)
    )
    search_tasks = [
        client.search(
            query,
            max_results=max_results,
            include_raw_content=True,
            topic=topic,
        )
        for query in queries
    ]
    search_results = await asyncio.gather(*search_tasks)

    # --- 2. Deduplicate by URL ---
    unique: dict[str, dict] = {}
    for response in search_results:
        for result in response["results"]:
            url = result["url"]
            if url not in unique:
                unique[url] = {**result, "query": response["query"]}

    if not unique:
        return "No valid search results found. Try different queries or another API."

    # --- 3. Summarize each result ---
    max_chars = configurable.max_content_length
    model = init_chat_model(
        model=configurable.summarization_model,
        max_tokens=configurable.summarization_model_max_tokens,
        api_key=_get_model_api_key(configurable.summarization_model, config),
        tags=["langsmith:nostream"],
    ).with_structured_output(Summary).with_retry(
        stop_after_attempt=configurable.max_structured_output_retries
    )

    async def _maybe_summarize(result: dict) -> str | None:
        raw = result.get("raw_content")
        if not raw:
            return None
        return await summarize_webpage(model, raw[:max_chars])

    summaries = await asyncio.gather(
        *[_maybe_summarize(r) for r in unique.values()]
    )

    # --- 4. Format output ---
    lines = ["Search results:\n"]
    for i, ((url, result), summary) in enumerate(zip(unique.items(), summaries)):
        lines.append(f"\n--- SOURCE {i + 1}: {result['title']} ---")
        lines.append(f"URL: {url}\n")
        lines.append(f"SUMMARY:\n{summary if summary else result['content']}\n")
        lines.append("-" * 80)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Reflection Tool
# ---------------------------------------------------------------------------

@tool("Strategic reflection tool for research planning")
def think_tool(reflection: str) -> str:
    """Pause to reflect on research progress and plan next steps.

    Use after each search to analyze results, assess gaps, and decide whether
    to continue searching or conclude.

    Args:
        reflection: Your detailed reflection on findings, gaps, and next steps.

    Returns:
        Confirmation that the reflection was recorded.
    """
    return f"Reflection recorded: {reflection}"


# ---------------------------------------------------------------------------
# MCP Tool Loading
# ---------------------------------------------------------------------------

async def load_mcp_tools(
    config: RunnableConfig, existing_names: set[str]
) -> list[BaseTool]:
    """Load tools from a configured MCP server.

    This is a simplified loader — no OAuth/Supabase token exchange.
    For authenticated MCP servers, add your auth logic here.
    """
    configurable = Configuration.from_runnable_config(config)
    mcp = configurable.mcp_config
    if not mcp or not mcp.url or not mcp.tools:
        return []

    server_url = mcp.url.rstrip("/") + "/mcp"
    server_config = {
        "server_1": {
            "url": server_url,
            "transport": "streamable_http",
        }
    }

    try:
        client = MultiServerMCPClient(server_config)
        available = await client.get_tools()
    except Exception as e:
        logging.warning(f"MCP server connection failed: {e}")
        return []

    configured: list[BaseTool] = []
    for mcp_tool in available:
        if mcp_tool.name in existing_names:
            logging.warning(f"MCP tool '{mcp_tool.name}' conflicts — skipping")
            continue
        if mcp_tool.name not in set(mcp.tools):
            continue
        configured.append(mcp_tool)
    return configured


# ---------------------------------------------------------------------------
# Native Web Search Detection
# ---------------------------------------------------------------------------

def openai_websearch_called(response) -> bool:
    """Detect if OpenAI's native web search was used."""
    tool_outputs = response.additional_kwargs.get("tool_outputs")
    if not tool_outputs:
        return False
    return any(to.get("type") == "web_search_call" for to in tool_outputs)


def anthropic_websearch_called(response) -> bool:
    """Detect if Anthropic's native web search was used."""
    try:
        usage = response.response_metadata.get("usage", {})
        server_tool_use = usage.get("server_tool_use", {})
        return server_tool_use.get("web_search_requests", 0) > 0
    except (AttributeError, TypeError):
        return False


# ---------------------------------------------------------------------------
# Tool Assembly
# ---------------------------------------------------------------------------

async def get_search_tools(search_api: SearchAPI) -> list:
    """Return raw tool definitions for native search, or BaseTool for Tavily."""
    if search_api == SearchAPI.ANTHROPIC:
        return [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}]
    if search_api == SearchAPI.OPENAI:
        return [{"type": "web_search_preview"}]
    if search_api == SearchAPI.TAVILY:
        tavily_search.metadata = {
            **(tavily_search.metadata or {}),
            "type": "search",
            "name": "web_search",
        }
        return [tavily_search]
    return []


async def get_all_tools(config: RunnableConfig) -> list:
    """Assemble the complete toolkit: core + search + MCP."""
    from langchain_core.tools import tool as make_tool

    from deep_research.state import ResearchComplete

    tools: list = [make_tool(ResearchComplete), think_tool]

    configurable = Configuration.from_runnable_config(config)
    search_api_value = configurable.search_api
    if isinstance(search_api_value, str):
        search_api_value = SearchAPI(search_api_value)

    search_tools = await get_search_tools(search_api_value)
    tools.extend(search_tools)

    existing_names = {
        t.name if hasattr(t, "name") else t.get("name", "web_search")
        for t in tools
    }
    mcp_tools = await load_mcp_tools(config, existing_names)
    tools.extend(mcp_tools)
    return tools


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _get_tavily_key(config: RunnableConfig) -> str:
    import os
    return os.getenv("TAVILY_API_KEY")


def _get_model_api_key(model_name: str, config: RunnableConfig):
    import os
    name = model_name.lower()
    if name.startswith("openai:"):
        return os.getenv("OPENAI_API_KEY")
    if name.startswith("anthropic:"):
        return os.getenv("ANTHROPIC_API_KEY")
    if name.startswith("google") or name.startswith("gemini"):
        return os.getenv("GOOGLE_API_KEY")
    return None
