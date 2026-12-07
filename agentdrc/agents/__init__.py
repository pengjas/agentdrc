"""Agent architectures. Each module exposes ``build_graph(...)`` and ``recursion_limit(iterations)``."""

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages
from typing_extensions import NotRequired


class AgentState(TypedDict):
    """Graph state shared by all agents (each agent uses the subset it needs)."""
    messages: Annotated[list, add_messages]
    user_query: str
    tool_call_count: NotRequired[int]
    last_tool_name: NotRequired[str]
    tool_timeout: NotRequired[bool]
    agent_observation: NotRequired[str]
    # planner outputs
    initial_plan: NotRequired[str]
    initial_tool_calls: NotRequired[list]
    # MAS context compression
    selected_context: NotRequired[str]
    geometric_info: NotRequired[str]


AGENTS = ("react", "planner_checker", "mas")
