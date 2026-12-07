"""Single-agent ReAct baseline: LLM <-> tools loop."""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from ..llm import invoke_llm
from ..prompts import SYSTEM_PROMPT
from . import AgentState


def recursion_limit(iterations: int) -> int:
    return 2 * iterations  # one iteration = call_llm + call_tools


def initial_messages(user_query: str) -> list:
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_query)]


def build_graph(llm, tools, tool_node, **_):
    llm_with_tools = llm.bind_tools(tools)

    def call_llm(state: AgentState):
        print("\n=== NODE: call_llm ===", flush=True)
        response = invoke_llm(llm_with_tools, state["messages"])
        print(response, flush=True)
        return {"messages": [response]}

    def route(state: AgentState):
        return "tools" if state["messages"][-1].tool_calls else END

    g = StateGraph(AgentState)
    g.add_node("call_llm", call_llm)
    g.add_node("tools", tool_node)
    g.set_entry_point("call_llm")
    g.add_conditional_edges("call_llm", route, ["tools", END])
    g.add_edge("tools", "call_llm")
    return g.compile()
