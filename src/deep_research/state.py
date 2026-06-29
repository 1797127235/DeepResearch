"""Graph state definitions and data structures for the Deep Research agent."""

import operator
from typing import Annotated

from langchain_core.messages import MessageLikeRepresentation
from langgraph.graph import MessagesState
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

# ---------------------------------------------------------------------------
# Structured Outputs (used by models for tool calling / structured responses)
# ---------------------------------------------------------------------------

class ConductResearch(BaseModel):
    """Call this tool to delegate a research task to a sub-agent."""

    research_topic: str = Field(
        description=(
            "The topic to research. Should be a single, well-defined topic "
            "described in high detail (at least a paragraph)."
        ),
    )


class ResearchComplete(BaseModel):
    """Call this tool to indicate that the research is complete."""


class Summary(BaseModel):
    """Structured summary of a webpage."""

    summary: str
    key_excerpts: str


class ClarifyWithUser(BaseModel):
    """Determines whether the agent should ask the user a clarifying question."""

    need_clarification: bool = Field(
        description="Whether the user needs to be asked a clarifying question.",
    )
    question: str = Field(
        description="A question to ask the user to clarify the report scope.",
    )
    verification: str = Field(
        description="Acknowledge that research will start based on the provided info.",
    )


class ResearchQuestion(BaseModel):
    """A research brief that guides the overall research direction."""

    research_brief: str = Field(
        description="A detailed research question that will guide the research.",
    )


# ---------------------------------------------------------------------------
# Reducer Helpers
# ---------------------------------------------------------------------------

def override_reducer(current_value, new_value):
    """Reducer that allows full override via ``{"type": "override", "value": ...}``."""
    if isinstance(new_value, dict) and new_value.get("type") == "override":
        return new_value.get("value", new_value)
    return operator.add(current_value, new_value)


# ---------------------------------------------------------------------------
# State Definitions
# ---------------------------------------------------------------------------

class AgentInputState(MessagesState):
    """Input state — only the user ``messages``."""


class AgentState(MessagesState):
    """Main agent state shared across the top-level graph."""

    supervisor_messages: Annotated[list[MessageLikeRepresentation], override_reducer]
    research_brief: str | None
    raw_notes: Annotated[list[str], override_reducer] = []
    notes: Annotated[list[str], override_reducer] = []
    final_report: str


class SupervisorState(TypedDict):
    """State for the supervisor that manages research delegation."""

    supervisor_messages: Annotated[list[MessageLikeRepresentation], override_reducer]
    research_brief: str
    notes: Annotated[list[str], override_reducer] = []
    research_iterations: int
    raw_notes: Annotated[list[str], override_reducer] = []


class ResearcherState(TypedDict):
    """State for an individual researcher sub-agent."""

    researcher_messages: Annotated[list[MessageLikeRepresentation], operator.add]
    tool_call_iterations: int
    research_topic: str
    compressed_research: str
    raw_notes: Annotated[list[str], override_reducer] = []


class ResearcherOutputState(BaseModel):
    """Output returned by each researcher sub-agent to the supervisor."""

    compressed_research: str
    raw_notes: Annotated[list[str], override_reducer] = []
