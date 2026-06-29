"""Configuration management for the Deep Research agent."""

import os
from enum import Enum
from typing import Any, List

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field


class SearchAPI(Enum):
    """Supported search backends."""

    TAVILY = "tavily"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    NONE = "none"


class MCPConfig(BaseModel):
    """Configuration for a single MCP server."""

    url: str | None = None
    tools: List[str] | None = None


class Configuration(BaseModel):
    """All configurable knobs for the agent, adjustable via LangGraph Studio."""

    # --- General ---
    allow_clarification: bool = Field(
        default=True,
        description="Whether to ask the user clarifying questions before research.",
    )
    max_structured_output_retries: int = Field(default=3, ge=1, le=10)

    # --- Research Budget ---
    max_concurrent_research_units: int = Field(
        default=5, ge=1, le=20,
        description="Max parallel sub-agents per supervisor iteration.",
    )
    max_researcher_iterations: int = Field(
        default=6, ge=1, le=20,
        description="Max supervisor iterations before forcing completion.",
    )
    max_react_tool_calls: int = Field(
        default=10, ge=1, le=30,
        description="Max tool-call iterations per individual researcher.",
    )

    # --- Search ---
    search_api: SearchAPI = Field(default=SearchAPI.TAVILY)
    max_content_length: int = Field(
        default=50_000, ge=1_000, le=200_000,
        description="Max chars of raw webpage content before summarization.",
    )

    # --- Models ---
    summarization_model: str = Field(default="openai:gpt-4.1-mini")
    summarization_model_max_tokens: int = Field(default=8192)

    research_model: str = Field(default="openai:gpt-4.1")
    research_model_max_tokens: int = Field(default=10_000)

    compression_model: str = Field(default="openai:gpt-4.1")
    compression_model_max_tokens: int = Field(default=8192)

    final_report_model: str = Field(default="openai:gpt-4.1")
    final_report_model_max_tokens: int = Field(default=10_000)

    # --- MCP ---
    mcp_config: MCPConfig | None = None
    mcp_prompt: str | None = None

    model_config = {"arbitrary_types_allowed": True}

    # ------------------------------------------------------------------
    @classmethod
    def from_runnable_config(
        cls, config: RunnableConfig | None = None
    ) -> "Configuration":
        """Build a Configuration from a RunnableConfig, falling back to env vars."""
        configurable = config.get("configurable", {}) if config else {}
        field_names = list(cls.model_fields.keys())
        values: dict[str, Any] = {
            name: os.environ.get(name.upper(), configurable.get(name))
            for name in field_names
        }
        return cls(**{k: v for k, v in values.items() if v is not None})
