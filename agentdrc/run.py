"""Run one DRC-fixing agent on one task.

Example (from inside a task directory, e.g. a copy of benchmark/L1/level1/q1)::

    python -m agentdrc.run --agent mas --provider openai --model gpt-5-mini --drc_rpt_path prompt.txt

Writes ``cost.json`` to ``$AGENT_RESULT_DIR`` (default: cwd). The fixed layout is written to
``./modified.gds`` and the last DRC report to ``./report.lyrdb``.
"""

import argparse
import datetime
import json
import os

from langgraph.errors import GraphRecursionError

from .agents import AGENTS, mas, planner_checker, react
from .llm import PROVIDERS, TOKENS, create_llm
from .tool_node import TOOL_CALLS, ToolNode
from .tools import get_tools

DEFAULT_MODELS = {"openai": "gpt-5-mini", "google": "gemini-3-flash-preview"}
SEP = "=" * 80


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run an LLM agent that fixes DRC errors in a GDS layout.")
    p.add_argument("--drc_rpt_path", required=True, help="Task prompt file (DRC report + input GDS path).")
    p.add_argument("--agent", choices=AGENTS, default="mas")
    p.add_argument("--provider", choices=PROVIDERS, default="openai")
    p.add_argument("--model", help="Model name (default: gpt-5-mini for openai, gemini-3-flash-preview for google).")
    p.add_argument("--base_url", help="Server URL for --provider openai_compatible (e.g. http://localhost:8000/v1).")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--iterations", type=int, default=10, help="Tool-call budget (bounds the graph recursion limit).")
    p.add_argument("--tool_timeout", type=int, default=1200, help="Seconds before a tool process is killed.")
    p.add_argument("--vision", action="store_true", help="query_with_pts also returns rendered layout images.")
    g = p.add_argument_group("ablations")
    g.add_argument("--flat_context", action="store_true",
                   help="query_with_pts output without level headers / proximity ordering (shapes shuffled).")
    g.add_argument("--no_planner", action="store_true", help="MAS without the planner node.")
    g.add_argument("--no_context_select", action="store_true", help="MAS without the context-selection node.")
    g.add_argument("--no_geo_summary", action="store_true", help="MAS without the geometric-summary node.")
    args = p.parse_args(argv)
    args.model = args.model or DEFAULT_MODELS.get(args.provider)
    if not args.model:
        p.error(f"--model is required for provider '{args.provider}'.")
    if args.agent != "mas" and (args.no_planner or args.no_context_select or args.no_geo_summary):
        p.error("--no_* ablations only apply to --agent mas.")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.flat_context:
        os.environ["AGENTDRC_FLAT_CONTEXT"] = "1"

    print(f"\n{SEP}\nDRC agent run | {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n{vars(args)}\n{SEP}\n", flush=True)
    with open(args.drc_rpt_path) as f:
        user_query = f.read()

    llm = create_llm(args.provider, args.model, args.temperature, base_url=args.base_url)
    tools = get_tools(vision=args.vision)
    tool_node = ToolNode(tools, provider=args.provider, timeout=args.tool_timeout)

    module = {"react": react, "planner_checker": planner_checker, "mas": mas}[args.agent]
    if args.agent == "mas":
        opts = dict(planner=not args.no_planner, context_select=not args.no_context_select,
                    geo_summary=not args.no_geo_summary)
        graph = mas.build_graph(llm, tools, tool_node, provider=args.provider, **opts)
        limit = mas.recursion_limit(args.iterations, **opts)
    else:
        graph = module.build_graph(llm, tools, tool_node)
        limit = module.recursion_limit(args.iterations)

    state = {"messages": module.initial_messages(user_query), "user_query": user_query, "tool_call_count": 0}
    status = "COMPLETE"
    try:
        graph.invoke(state, {"recursion_limit": limit})
    except GraphRecursionError:
        status = "RECURSION LIMIT REACHED"
    except Exception as e:  # keep going so cost / tool counts are still reported
        status = f"FAILED ({type(e).__name__}: {e})"
    finally:
        cost = TOKENS.summary(args.model)
        out_dir = os.environ.get("AGENT_RESULT_DIR") or os.getcwd()
        with open(os.path.join(out_dir, "cost.json"), "w") as f:
            json.dump(cost, f, indent=2)
        print(f"\n{SEP}")
        print(f"AGENT RUN {status}. TOTAL TOOL CALLS: {TOOL_CALLS['count']}")
        print(f"TOKENS: input={cost['input_tokens']} output={cost['output_tokens']} | "
              f"ESTIMATED COST: ${cost['total_cost_usd']:.6f}")
        print(SEP, flush=True)


if __name__ == "__main__":
    main()
