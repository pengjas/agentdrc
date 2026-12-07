"""Multi-agent DRC fixer (MAS).

Full graph::

    planner --(last tool was query_with_pts)--> context_select -> geometric_summary -> checker -> tools -> planner
            \\--(otherwise)-----------------------------------------------------------> checker
            \\--(no tool call)--> END

* planner            proposes the next tool call(s) from the full conversation (not executed).
* context_select     picks the <=4 shapes from the last ``query_with_pts`` output that matter.
* geometric_summary  turns the selected shapes into bounding boxes, relative positions and spacings.
* checker            validates/refines the planner's call using that geometry and executes it.

Ablations (see ``--no-planner``, ``--no-context-select``, ``--no-geo-summary``):

* no context_select  -> geometric_summary works directly on the raw tool output.
* no geo_summary     -> the checker receives the selected context instead of the geometric summary.
* no planner         -> the checker acts on the full conversation (ReAct-style); after
                        ``query_with_pts`` the raw tool output in the history is replaced by the
                        compressed context produced by context_select / geometric_summary.
"""

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph

from ..llm import flatten_tool_history, invoke_llm
from ..prompts import (SYSTEM_PROMPT, checker_after_query_prompt, checker_default_prompt,
                       context_select_prompt, geometric_summary_prompt)
from . import AgentState

QUERY_TOOL = "query_with_pts"


def recursion_limit(iterations: int, planner=True, context_select=True, geo_summary=True) -> int:
    per_iteration = 4 if (planner and context_select and geo_summary) else 3
    return per_iteration * iterations + 1


def initial_messages(user_query: str) -> list:
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_query)]


def _last_tool_output(state: AgentState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, ToolMessage):
            return msg.content
    return ""


def _replace_tool_outputs(state: AgentState, text: str) -> list:
    """Replace everything after the last AIMessage (raw tool outputs/images) with ``text``."""
    messages = state["messages"]
    idx = next((i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], AIMessage)), None)
    if idx is None or not messages[idx].tool_calls:
        return [HumanMessage(content=text)]
    updates = [RemoveMessage(id=m.id) for m in messages[idx + 1:]]
    updates += [ToolMessage(content=text, name=tc["name"], tool_call_id=tc["id"]) for tc in messages[idx].tool_calls]
    return updates


def build_graph(llm, tools, tool_node, provider="openai", planner=True, context_select=True, geo_summary=True, **_):
    llm_with_tools = llm.bind_tools(tools)

    def task_description(state: AgentState) -> str:
        if planner:
            return (f"Initial Plan:\n{state.get('initial_plan', '')}\n\n"
                    f"Initial Tool Calls:\n{state.get('initial_tool_calls', [])}")
        return f"User Query:\n{state['user_query']}"

    # ---------------- nodes ----------------

    def plan(state: AgentState):
        print("\n=== NODE: planner ===", flush=True)
        messages = state["messages"]
        if provider == "google":
            messages = flatten_tool_history(messages)
        response = invoke_llm(llm_with_tools, messages)
        print(f"plan: {response.content or '[tool calls only]'}\ntool_calls: {response.tool_calls}", flush=True)
        # The plan is NOT added to the history; only the checker's verified AIMessage is.
        return {"initial_plan": response.content or "", "initial_tool_calls": response.tool_calls or []}

    def select_context(state: AgentState):
        print("\n=== NODE: context_select ===", flush=True)
        prompt = context_select_prompt(_last_tool_output(state), task_description(state))
        selected = invoke_llm(llm, [HumanMessage(content=prompt)]).content
        print(selected, flush=True)
        update = {"selected_context": selected}
        if not planner and not geo_summary:
            update["messages"] = _replace_tool_outputs(state, selected)
        return update

    def summarize_geometry(state: AgentState):
        print("\n=== NODE: geometric_summary ===", flush=True)
        if context_select:
            prompt = geometric_summary_prompt(state.get("selected_context", ""), "selected context", task_description(state))
        else:
            prompt = geometric_summary_prompt(_last_tool_output(state), "tool result", task_description(state))
        info = invoke_llm(llm, [HumanMessage(content=prompt)]).content
        print(info, flush=True)
        update = {"geometric_info": info}
        if not planner:
            update["messages"] = _replace_tool_outputs(state, info)
        return update

    def check(state: AgentState):
        print("\n=== NODE: checker ===", flush=True)
        if not planner:
            response = invoke_llm(llm_with_tools, state["messages"])
            print(response, flush=True)
            return {"messages": [response]}

        plan_text, plan_calls = state.get("initial_plan", ""), state.get("initial_tool_calls", [])
        if state.get("last_tool_name") == QUERY_TOOL:
            if geo_summary:
                geometry, label = state.get("geometric_info", ""), "Geometric Information"
            elif context_select:
                geometry, label = state.get("selected_context", ""), "Selected Context"
            else:
                geometry, label = _last_tool_output(state), "Tool Result"
            prompt = checker_after_query_prompt(state["user_query"], geometry, label, plan_text, plan_calls)
        else:
            prompt = checker_default_prompt(state.get("agent_observation") or state["user_query"], plan_text, plan_calls)

        response = invoke_llm(llm_with_tools, [HumanMessage(content=prompt)])
        print(response, flush=True)
        if not response.tool_calls and plan_calls:
            print("[checker] no tool calls returned; falling back to the planner's calls", flush=True)
            response = AIMessage(content=response.content or "Using initial plan as-is", tool_calls=plan_calls)
        return {"messages": [response]}

    # ---------------- routing ----------------

    def compression_entry():
        if context_select:
            return "context_select"
        if geo_summary:
            return "geometric_summary"
        return "checker"

    def after_plan(state: AgentState):
        if not state.get("initial_tool_calls"):
            return END
        return compression_entry() if state.get("last_tool_name") == QUERY_TOOL else "checker"

    def after_check(state: AgentState):
        return "tools" if state["messages"][-1].tool_calls else END

    def after_tools(state: AgentState):
        if state.get("tool_timeout"):
            return END
        if planner:
            return "planner"
        return compression_entry() if state.get("last_tool_name") == QUERY_TOOL else "checker"

    # ---------------- graph ----------------

    g = StateGraph(AgentState)
    g.add_node("checker", check)
    g.add_node("tools", tool_node)
    if planner:
        g.add_node("planner", plan)
        g.set_entry_point("planner")
        g.add_conditional_edges("planner", after_plan, [compression_entry(), "checker", END])
    else:
        g.set_entry_point("checker")
    if context_select:
        g.add_node("context_select", select_context)
        g.add_edge("context_select", "geometric_summary" if geo_summary else "checker")
    if geo_summary:
        g.add_node("geometric_summary", summarize_geometry)
        g.add_edge("geometric_summary", "checker")
    g.add_conditional_edges("checker", after_check, ["tools", END])
    g.add_conditional_edges("tools", after_tools, list({"planner" if planner else "checker", compression_entry(), "checker", END}))
    return g.compile()
