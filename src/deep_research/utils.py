"""Utility helpers: date formatting, API key lookup, token-limit handling."""

import os
from datetime import datetime

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, MessageLikeRepresentation
from langchain_core.runnables import RunnableConfig

# ---------------------------------------------------------------------------
# Date
# ---------------------------------------------------------------------------

def get_today_str() -> str:
    """Return a human-readable date string, e.g. 'Mon Jan 15, 2024'."""
    now = datetime.now()
    return f"{now:%a} {now:%b} {now.day}, {now:%Y}"


# ---------------------------------------------------------------------------
# API Keys
# ---------------------------------------------------------------------------

def get_api_key_for_model(model_name: str, config: RunnableConfig):
    """Look up the API key for a model from environment variables."""
    name = model_name.lower()
    if name.startswith("openai:"):
        return os.getenv("OPENAI_API_KEY")
    if name.startswith("anthropic:"):
        return os.getenv("ANTHROPIC_API_KEY")
    if name.startswith("google") or name.startswith("gemini"):
        return os.getenv("GOOGLE_API_KEY")
    return None


# ---------------------------------------------------------------------------
# Webpage Summarization
# ---------------------------------------------------------------------------

async def summarize_webpage(model: BaseChatModel, webpage_content: str) -> str:
    """Summarize webpage content with a 60-second timeout.

    Falls back to returning the original content on failure.
    """
    import asyncio

    from deep_research.prompts import summarize_webpage_prompt

    try:
        prompt = summarize_webpage_prompt.format(
            webpage_content=webpage_content, date=get_today_str()
        )
        summary = await asyncio.wait_for(
            model.ainvoke([HumanMessage(content=prompt)]), timeout=60.0
        )
        return (
            f"<summary>\n{summary.summary}\n</summary>\n\n"
            f"<key_excerpts>\n{summary.key_excerpts}\n</key_excerpts>"
        )
    except TimeoutError:
        return webpage_content
    except Exception:
        return webpage_content


# ---------------------------------------------------------------------------
# Message Helpers
# ---------------------------------------------------------------------------

def remove_up_to_last_ai_message(
    messages: list[MessageLikeRepresentation],
) -> list[MessageLikeRepresentation]:
    """Truncate message history up to (but not including) the last AI message."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], AIMessage):
            return messages[:i]
    return messages


def get_notes_from_tool_calls(messages: list[MessageLikeRepresentation]) -> list[str]:
    """Extract content from all ToolMessages in the list."""
    from langchain_core.messages import filter_messages
    return [
        msg.content
        for msg in filter_messages(messages, include_types="tool")
    ]


# ---------------------------------------------------------------------------
# Token Limit Handling
# ---------------------------------------------------------------------------

def is_token_limit_exceeded(exception: Exception, model_name: str = None) -> bool:
    """Check whether an exception indicates a token/context limit error."""
    error_str = str(exception).lower()
    class_name = exception.__class__.__name__

    # Common patterns across providers
    token_keywords = [
        "token", "context", "length", "maximum context",
        "reduce", "prompt is too long", "resource",
    ]
    if any(kw in error_str for kw in token_keywords):
        if class_name in (
            "BadRequestError", "InvalidRequestError",
            "ResourceExhausted", "GoogleGenerativeAIFetchError",
        ):
            return True

    if getattr(exception, "code", None) == "context_length_exceeded":
        return True

    return False
