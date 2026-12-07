"""Planner-Checker baseline: planner -> checker -> tools -> planner.

The planner proposes a tool call (it has tools bound but its calls are never executed);
the proposal is passed to the checker as text, and only the checker's tool calls run.
"""

import json

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from ..llm import invoke_llm
from ..prompts import CHECKER_PROMPT, PLANNER_PROMPT
from . import AgentState


def recursion_limit(iterations: int) -> int:
    return 3 * iterations  # planner + checker + tools


def initial_messages(user_query: str) -> list:
    return [HumanMessage(content=user_query)]


def format_proposal(response) -> str:
    parts = [str(response.content)] if response.content else []
    if response.tool_calls:
        parts.append("\nPROPOSED ACTION:")
        for tc in response.tool_calls:
            parts.append(f"  Tool: `{tc['name']}`")
            parts.append(f"  Arguments:\n{json.dumps(tc['args'], indent=4)}")
    return "\n".join(parts)


def build_graph(llm, tools, tool_node, **_):
    llm_with_tools = llm.bind_tools(tools)
    planner_system = SystemMessage(content=PLANNER_PROMPT)
    checker_system = SystemMessage(content=CHECKER_PROMPT)

    def planner(state: AgentState):
        print("\n=== NODE: planner ===", flush=True)
        response = invoke_llm(llm_with_tools, [planner_system] + state["messages"])
        proposal = format_proposal(response)
        print(proposal, flush=True)
        return {"initial_plan": proposal}

    def checker(state: AgentState):
        print("\n=== NODE: checker ===", flush=True)
        proposal = HumanMessage(content=(
            f"=== PLANNER PROPOSAL ===\n{state['initial_plan']}\n\n"
            "Review the above proposal. If correct, execute it exactly. "
            "If incorrect or suboptimal, briefly explain the issue and execute the corrected version."
        ))
        response = invoke_llm(llm_with_tools, [checker_system] + state["messages"] + [proposal])
        print(response, flush=True)
        return {"messages": [response]}

    def route(state: AgentState):
        return "tools" if state["messages"][-1].tool_calls else END

    g = StateGraph(AgentState)
    g.add_node("planner", planner)
    g.add_node("checker", checker)
    g.add_node("tools", tool_node)
    g.set_entry_point("planner")
    g.add_edge("planner", "checker")
    g.add_conditional_edges("checker", route, ["tools", END])
    g.add_edge("tools", "planner")
    return g.compile()
