"""Main LangGraph implementation for the Deep Research agent.

Architecture
------------
Main Graph
├── clarify_with_user        — ask clarifying questions if needed
├── write_research_brief     — transform user messages into a research brief
├── research_supervisor      — supervisor subgraph (delegates to researchers)
│   ├── supervisor              — decide which topics to research
│   └── supervisor_tools        — execute delegation (parallel researchers)
│       └── researcher_subgraph — each runs in parallel
│           ├── researcher          — call search tools
│           ├── researcher_tools    — execute tool calls
│           └── compress_research   — compress findings
└── final_report_generation  — synthesize all findings into a report
"""

import asyncio
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    filter_messages,
    get_buffer_string,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from deep_research.configuration import Configuration
from deep_research.prompts import (
    clarify_with_user_instructions,
    compress_research_simple_human_message,
    compress_research_system_prompt,
    final_report_generation_prompt,
    lead_researcher_prompt,
    research_system_prompt,
    transform_messages_into_research_topic_prompt,
)
from deep_research.state import (
    AgentInputState,
    AgentState,
    ClarifyWithUser,
    ConductResearch,
    ResearchComplete,
    ResearcherOutputState,
    ResearcherState,
    ResearchQuestion,
    SupervisorState,
)
from deep_research.tools import (
    anthropic_websearch_called,
    get_all_tools,
    openai_websearch_called,
    think_tool,
)
from deep_research.utils import (
    get_api_key_for_model,
    get_notes_from_tool_calls,
    get_today_str,
    is_token_limit_exceeded,
    remove_up_to_last_ai_message,
)

# Single configurable model instance reused across nodes
configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)


# ═══════════════════════════════════════════════════════════════════════════
# Main Graph Nodes
# ═══════════════════════════════════════════════════════════════════════════

async def clarify_with_user(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["write_research_brief", "__end__"]]:
    """Ask the user a clarifying question if the research scope is unclear."""
    configurable = Configuration.from_runnable_config(config)

    if not configurable.allow_clarification:
        return Command(goto="write_research_brief")

    model = (
        configurable_model
        .with_structured_output(ClarifyWithUser)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config({
            "model": configurable.research_model,
            "max_tokens": configurable.research_model_max_tokens,
            "api_key": get_api_key_for_model(configurable.research_model, config),
            "tags": ["langsmith:nostream"],
        })
    )

    prompt = clarify_with_user_instructions.format(
        messages=get_buffer_string(state["messages"]), date=get_today_str()
    )
    response = await model.ainvoke([HumanMessage(content=prompt)])

    if response.need_clarification:
        return Command(
            goto=END,
            update={"messages": [AIMessage(content=response.question)]},
        )
    return Command(
        goto="write_research_brief",
        update={"messages": [AIMessage(content=response.verification)]},
    )


async def write_research_brief(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["research_supervisor"]]:
    """Transform user messages into a structured research brief."""
    configurable = Configuration.from_runnable_config(config)

    model = (
        configurable_model
        .with_structured_output(ResearchQuestion)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config({
            "model": configurable.research_model,
            "max_tokens": configurable.research_model_max_tokens,
            "api_key": get_api_key_for_model(configurable.research_model, config),
            "tags": ["langsmith:nostream"],
        })
    )

    prompt = transform_messages_into_research_topic_prompt.format(
        messages=get_buffer_string(state.get("messages", [])), date=get_today_str()
    )
    response = await model.ainvoke([HumanMessage(content=prompt)])

    supervisor_prompt = lead_researcher_prompt.format(
        date=get_today_str(),
        max_concurrent_research_units=configurable.max_concurrent_research_units,
        max_researcher_iterations=configurable.max_researcher_iterations,
    )

    return Command(
        goto="research_supervisor",
        update={
            "research_brief": response.research_brief,
            "supervisor_messages": {
                "type": "override",
                "value": [
                    SystemMessage(content=supervisor_prompt),
                    HumanMessage(content=response.research_brief),
                ],
            },
        },
    )


async def final_report_generation(
    state: AgentState, config: RunnableConfig
):
    """Synthesize all research findings into a comprehensive report."""
    notes = state.get("notes", [])
    cleared_state = {"notes": {"type": "override", "value": []}}
    findings = "\n".join(notes)

    configurable = Configuration.from_runnable_config(config)
    writer_config = {
        "model": configurable.final_report_model,
        "max_tokens": configurable.final_report_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.final_report_model, config),
        "tags": ["langsmith:nostream"],
    }

    # Retry with progressive truncation on token-limit errors
    max_retries = 3
    for attempt in range(max_retries + 1):
        try:
            prompt = final_report_generation_prompt.format(
                research_brief=state.get("research_brief", ""),
                messages=get_buffer_string(state.get("messages", [])),
                findings=findings,
                date=get_today_str(),
            )
            report = await configurable_model.with_config(writer_config).ainvoke(
                [HumanMessage(content=prompt)]
            )
            return {
                "final_report": report.content,
                "messages": [report],
                **cleared_state,
            }
        except Exception as e:
            if not is_token_limit_exceeded(e, configurable.final_report_model):
                return {
                    "final_report": f"Error generating final report: {e}",
                    "messages": [AIMessage(content="Report generation failed")],
                    **cleared_state,
                }
            findings = findings[: int(len(findings) * 0.6)]

    return {
        "final_report": "Error: Maximum retries exceeded",
        "messages": [AIMessage(content="Failed after max retries")],
        **cleared_state,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Supervisor Subgraph
# ═══════════════════════════════════════════════════════════════════════════

async def supervisor(
    state: SupervisorState, config: RunnableConfig
) -> Command[Literal["supervisor_tools"]]:
    """Decide how to delegate research, using think_tool / ConductResearch / ResearchComplete."""
    configurable = Configuration.from_runnable_config(config)
    tools = [ConductResearch, ResearchComplete, think_tool]

    model = (
        configurable_model
        .bind_tools(tools)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config({
            "model": configurable.research_model,
            "max_tokens": configurable.research_model_max_tokens,
            "api_key": get_api_key_for_model(configurable.research_model, config),
            "tags": ["langsmith:nostream"],
        })
    )

    response = await model.ainvoke(state.get("supervisor_messages", []))

    return Command(
        goto="supervisor_tools",
        update={
            "supervisor_messages": [response],
            "research_iterations": state.get("research_iterations", 0) + 1,
        },
    )


async def supervisor_tools(
    state: SupervisorState, config: RunnableConfig
) -> Command[Literal["supervisor", "__end__"]]:
    """Execute supervisor tool calls: think_tool, ConductResearch, or ResearchComplete."""
    configurable = Configuration.from_runnable_config(config)
    messages = state.get("supervisor_messages", [])
    iterations = state.get("research_iterations", 0)
    last = messages[-1]

    # --- Exit conditions ---
    exceeded = iterations > configurable.max_researcher_iterations
    no_calls = not last.tool_calls
    complete = any(tc["name"] == "ResearchComplete" for tc in last.tool_calls)

    if exceeded or no_calls or complete:
        return Command(
            goto=END,
            update={
                "notes": get_notes_from_tool_calls(messages),
                "research_brief": state.get("research_brief", ""),
            },
        )

    tool_messages: list[ToolMessage] = []
    update_payload: dict = {"supervisor_messages": []}

    # --- think_tool calls ---
    for tc in [t for t in last.tool_calls if t["name"] == "think_tool"]:
        tool_messages.append(ToolMessage(
            content=f"Reflection recorded: {tc['args']['reflection']}",
            name="think_tool",
            tool_call_id=tc["id"],
        ))

    # --- ConductResearch calls (parallel delegation) ---
    research_calls = [t for t in last.tool_calls if t["name"] == "ConductResearch"]

    if research_calls:
        try:
            allowed = research_calls[:configurable.max_concurrent_research_units]
            overflow = research_calls[configurable.max_concurrent_research_units:]

            tasks = [
                researcher_subgraph.ainvoke({
                    "researcher_messages": [HumanMessage(content=tc["args"]["research_topic"])],
                    "research_topic": tc["args"]["research_topic"],
                }, config)
                for tc in allowed
            ]
            results = await asyncio.gather(*tasks)

            for obs, tc in zip(results, allowed):
                tool_messages.append(ToolMessage(
                    content=obs.get("compressed_research", "Error: max retries exceeded"),
                    name=tc["name"],
                    tool_call_id=tc["id"],
                ))

            for tc in overflow:
                tool_messages.append(ToolMessage(
                    content=f"Error: exceeded max concurrent units ({configurable.max_concurrent_research_units}).",
                    name="ConductResearch",
                    tool_call_id=tc["id"],
                ))

            raw_notes = "\n".join(
                "\n".join(obs.get("raw_notes", [])) for obs in results
            )
            if raw_notes:
                update_payload["raw_notes"] = [raw_notes]

        except Exception:
            return Command(
                goto=END,
                update={
                    "notes": get_notes_from_tool_calls(messages),
                    "research_brief": state.get("research_brief", ""),
                },
            )

    update_payload["supervisor_messages"] = tool_messages
    return Command(goto="supervisor", update=update_payload)


# Build supervisor subgraph
supervisor_builder = StateGraph(SupervisorState, context_schema=Configuration)
supervisor_builder.add_node("supervisor", supervisor)
supervisor_builder.add_node("supervisor_tools", supervisor_tools)
supervisor_builder.add_edge(START, "supervisor")
supervisor_subgraph = supervisor_builder.compile()


# ═══════════════════════════════════════════════════════════════════════════
# Researcher Subgraph
# ═══════════════════════════════════════════════════════════════════════════

async def researcher(
    state: ResearcherState, config: RunnableConfig
) -> Command[Literal["researcher_tools"]]:
    """Individual researcher that uses search tools to gather information."""
    configurable = Configuration.from_runnable_config(config)

    tools = await get_all_tools(config)
    if not tools:
        raise ValueError(
            "No tools found. Configure a search API or add MCP tools."
        )

    system_prompt = research_system_prompt.format(
        mcp_prompt=configurable.mcp_prompt or "",
        date=get_today_str(),
    )

    model = (
        configurable_model
        .bind_tools(tools)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config({
            "model": configurable.research_model,
            "max_tokens": configurable.research_model_max_tokens,
            "api_key": get_api_key_for_model(configurable.research_model, config),
            "tags": ["langsmith:nostream"],
        })
    )

    messages = [SystemMessage(content=system_prompt)] + state.get("researcher_messages", [])
    response = await model.ainvoke(messages)

    return Command(
        goto="researcher_tools",
        update={
            "researcher_messages": [response],
            "tool_call_iterations": state.get("tool_call_iterations", 0) + 1,
        },
    )


async def _execute_tool_safely(tool, args, config):
    """Run a tool, returning an error string instead of raising."""
    try:
        return await tool.ainvoke(args, config)
    except Exception as e:
        return f"Error executing tool: {e}"


async def researcher_tools(
    state: ResearcherState, config: RunnableConfig
) -> Command[Literal["researcher", "compress_research"]]:
    """Execute the researcher's tool calls and decide whether to continue or compress."""
    configurable = Configuration.from_runnable_config(config)
    messages = state.get("researcher_messages", [])
    last = messages[-1]

    has_tool_calls = bool(last.tool_calls)
    has_native_search = (
        openai_websearch_called(last) or anthropic_websearch_called(last)
    )

    if not has_tool_calls and not has_native_search:
        return Command(goto="compress_research")

    # Execute tool calls in parallel
    tools = await get_all_tools(config)
    tools_by_name = {
        t.name if hasattr(t, "name") else t.get("name", "web_search"): t
        for t in tools
    }

    observations = await asyncio.gather(*[
        _execute_tool_safely(tools_by_name[tc["name"]], tc["args"], config)
        for tc in last.tool_calls
    ])

    tool_outputs = [
        ToolMessage(content=obs, name=tc["name"], tool_call_id=tc["id"])
        for obs, tc in zip(observations, last.tool_calls)
    ]

    # Check exit conditions
    exceeded = state.get("tool_call_iterations", 0) >= configurable.max_react_tool_calls
    complete = any(tc["name"] == "ResearchComplete" for tc in last.tool_calls)

    if exceeded or complete:
        return Command(
            goto="compress_research",
            update={"researcher_messages": tool_outputs},
        )

    return Command(
        goto="researcher",
        update={"researcher_messages": tool_outputs},
    )


async def compress_research(
    state: ResearcherState, config: RunnableConfig
):
    """Compress all research findings into a clean, structured summary."""
    configurable = Configuration.from_runnable_config(config)
    model = configurable_model.with_config({
        "model": configurable.compression_model,
        "max_tokens": configurable.compression_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.compression_model, config),
        "tags": ["langsmith:nostream"],
    })

    messages = state.get("researcher_messages", [])
    messages = list(messages) + [HumanMessage(content=compress_research_simple_human_message)]

    for attempt in range(3):
        try:
            system_prompt = compress_research_system_prompt.format(date=get_today_str())
            response = await model.ainvoke([SystemMessage(content=system_prompt)] + messages)

            raw_notes = "\n".join(
                str(m.content)
                for m in filter_messages(messages, include_types=["tool", "ai"])
            )
            return {
                "compressed_research": str(response.content),
                "raw_notes": [raw_notes],
            }
        except Exception as e:
            if is_token_limit_exceeded(e, configurable.research_model):
                messages = remove_up_to_last_ai_message(messages)
            continue

    raw_notes = "\n".join(
        str(m.content)
        for m in filter_messages(messages, include_types=["tool", "ai"])
    )
    return {
        "compressed_research": "Error: Maximum retries exceeded",
        "raw_notes": [raw_notes],
    }


# Build researcher subgraph
researcher_builder = StateGraph(
    ResearcherState,
    output_schema=ResearcherOutputState,
    context_schema=Configuration,
)
researcher_builder.add_node("researcher", researcher)
researcher_builder.add_node("researcher_tools", researcher_tools)
researcher_builder.add_node("compress_research", compress_research)
researcher_builder.add_edge(START, "researcher")
researcher_builder.add_edge("compress_research", END)
researcher_subgraph = researcher_builder.compile()


# ═══════════════════════════════════════════════════════════════════════════
# Main Graph Assembly
# ═══════════════════════════════════════════════════════════════════════════

deep_research_builder = StateGraph(
    AgentState,
    input_schema=AgentInputState,
    context_schema=Configuration,
)

deep_research_builder.add_node("clarify_with_user", clarify_with_user)
deep_research_builder.add_node("write_research_brief", write_research_brief)
deep_research_builder.add_node("research_supervisor", supervisor_subgraph)
deep_research_builder.add_node("final_report_generation", final_report_generation)

deep_research_builder.add_edge(START, "clarify_with_user")
deep_research_builder.add_edge("research_supervisor", "final_report_generation")
deep_research_builder.add_edge("final_report_generation", END)

# Entry point referenced in langgraph.json
deep_research = deep_research_builder.compile()
