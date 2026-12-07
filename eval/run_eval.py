"""Parallel benchmark evaluation with pass@k.

Every task directory (one containing ``prompt.txt``) is attempted ``--n`` times. Each attempt
runs in its own sandbox copy of the task; afterwards the harness re-runs the ASAP7 DRC deck on
the agent's ``modified.gds`` and the attempt succeeds iff no violations remain.

    python eval/run_eval.py --benchmark benchmark/L1 benchmark/L2 --output results/mas_gpt5mini \\
        --n 10 --k 1 5 --parallel 8 -- --agent mas --provider openai --model gpt-5-mini

Everything after ``--`` is forwarded to ``python -m agentdrc.run``. Finished attempts
(``result.json`` present) are skipped, so an interrupted run can simply be restarted.
"""

import argparse
import glob
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRC_DECK = os.path.join(REPO, "agentdrc", "tools", "klayout", "asap7.lydrc")
COUNT_SCRIPT = os.path.join(REPO, "eval", "count_drc_errors.py")


def find_tasks(roots):
    tasks = []
    for root in roots:
        for prompt in glob.glob(os.path.join(root, "**", "prompt.txt"), recursive=True):
            tasks.append(os.path.dirname(os.path.abspath(prompt)))
    return sorted(set(tasks), key=_natural_key)


def _natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def count_drc_errors(gds, report):
    subprocess.run(["klayout", "-b", "-rd", f"in_gds={gds}", "-rd", f"report_file={report}", "-r", DRC_DECK],
                   capture_output=True, text=True)
    if not os.path.exists(report):
        return None
    out = subprocess.run(["klayout", "-b", "-rd", f"report={report}", "-r", COUNT_SCRIPT],
                         capture_output=True, text=True).stdout.strip().splitlines()
    return int(out[-1]) if out and out[-1].isdigit() else None


def run_attempt(task_dir, result_dir, agent_args, timeout):
    """Run one sandboxed attempt and write ``result_dir/result.json``."""
    result_file = os.path.join(result_dir, "result.json")
    if os.path.exists(result_file):
        with open(result_file) as f:
            return json.load(f)

    sandbox = os.path.join(result_dir, "sandbox")
    shutil.rmtree(sandbox, ignore_errors=True)
    shutil.copytree(task_dir, sandbox)

    env = dict(os.environ, AGENT_RESULT_DIR=result_dir, PYTHONUNBUFFERED="1",
               PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    log_path = os.path.join(result_dir, "agent_run.log")
    with open(log_path, "w") as log:
        try:
            subprocess.run([sys.executable, "-m", "agentdrc.run", "--drc_rpt_path", "prompt.txt", *agent_args],
                           cwd=sandbox, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            log.write(f"\n[eval] agent killed after {timeout}s\n")

    with open(log_path) as f:
        counts = re.findall(r"TOTAL TOOL CALLS: (\d+)", f.read())
    tool_calls = int(counts[-1]) if counts else 0

    modified = os.path.join(sandbox, "modified.gds")
    final_errors = count_drc_errors(modified, os.path.join(sandbox, "final_report.lyrdb")) if os.path.exists(modified) else None

    cost = {}
    cost_file = os.path.join(result_dir, "cost.json")
    if os.path.exists(cost_file):
        with open(cost_file) as f:
            cost = json.load(f)

    for name in ("modified.gds", "report.lyrdb", "final_report.lyrdb"):
        if os.path.exists(os.path.join(sandbox, name)):
            shutil.move(os.path.join(sandbox, name), os.path.join(result_dir, name))
    shutil.rmtree(sandbox, ignore_errors=True)

    result = {
        "success": final_errors == 0,
        "final_errors": final_errors,
        "tool_calls": tool_calls,
        "cost_usd": cost.get("total_cost_usd", 0.0),
        "input_tokens": cost.get("input_tokens", 0),
        "output_tokens": cost.get("output_tokens", 0),
    }
    with open(result_file, "w") as f:
        json.dump(result, f, indent=2)
    return result


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def aggregate(results_by_task, n, ks):
    """``results_by_task``: {task: [result, ...]} -> metrics dict."""
    if not results_by_task:
        return {}
    attempts = [r for rs in results_by_task.values() for r in rs]
    successes = [r for r in attempts if r["success"]]
    rates = [sum(r["success"] for r in rs) / n for rs in results_by_task.values()]
    metrics = {"tasks": len(results_by_task), "attempts": len(attempts)}
    for k in ks:
        metrics[f"pass@{k}"] = round(statistics.mean(
            pass_at_k(n, sum(r["success"] for r in rs), k) for rs in results_by_task.values()), 4)
    metrics["success_rate_mean"] = round(statistics.mean(rates), 4)
    metrics["success_rate_std"] = round(statistics.stdev(rates), 4) if len(rates) > 1 else 0.0
    metrics["avg_tool_calls"] = round(statistics.mean(r["tool_calls"] for r in attempts), 2)
    metrics["avg_tool_calls_success"] = (round(statistics.mean(r["tool_calls"] for r in successes), 2)
                                         if successes else None)
    metrics["total_cost_usd"] = round(sum(r["cost_usd"] for r in attempts), 6)
    metrics["avg_cost_usd"] = round(metrics["total_cost_usd"] / len(attempts), 6)
    metrics["avg_input_tokens"] = sum(r["input_tokens"] for r in attempts) // len(attempts)
    metrics["avg_output_tokens"] = sum(r["output_tokens"] for r in attempts) // len(attempts)
    return metrics


def main():
    argv = sys.argv[1:]
    agent_args = []
    if "--" in argv:
        i = argv.index("--")
        argv, agent_args = argv[:i], argv[i + 1:]

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark", nargs="+", default=[os.path.join(REPO, "benchmark", "L1"), os.path.join(REPO, "benchmark", "L2")],
                   help="Benchmark root(s); every sub-directory containing prompt.txt is a task.")
    p.add_argument("--output", required=True, help="Result directory.")
    p.add_argument("--n", type=int, default=10, help="Attempts per task.")
    p.add_argument("--k", type=int, nargs="+", default=[1, 5], help="k values for pass@k (k <= n).")
    p.add_argument("--parallel", type=int, default=8, help="Concurrent attempts.")
    p.add_argument("--timeout", type=int, default=7200, help="Wall-clock limit per attempt (s).")
    args = p.parse_args(argv)
    if shutil.which("klayout") is None:
        sys.exit("klayout not found on PATH.")

    output = os.path.abspath(args.output)
    roots = [os.path.abspath(b) for b in args.benchmark]
    # Results mirror the task paths relative to the benchmark roots' parent, e.g. L1/level1/q3/result2.
    base = os.path.commonpath(roots) if len(roots) > 1 else os.path.dirname(roots[0])
    tasks = find_tasks(args.benchmark)
    print(f"{len(tasks)} tasks x {args.n} attempts | agent args: {' '.join(agent_args) or '(defaults)'}")

    jobs = {}
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        for task in tasks:
            rel = os.path.relpath(task, base)
            for i in range(1, args.n + 1):
                result_dir = os.path.join(output, rel, f"result{i}")
                os.makedirs(result_dir, exist_ok=True)
                jobs[pool.submit(run_attempt, task, result_dir, agent_args, args.timeout)] = (rel, i)
        results = defaultdict(list)
        for done, fut in enumerate(as_completed(jobs), 1):
            rel, i = jobs[fut]
            try:
                r = fut.result()
            except Exception as e:  # harness error: count as failure
                r = {"success": False, "final_errors": None, "tool_calls": 0, "cost_usd": 0.0,
                     "input_tokens": 0, "output_tokens": 0, "error": str(e)}
            results[rel].append(r)
            status = "success" if r["success"] else f"fail (errors: {r['final_errors']})"
            print(f"[{done}/{len(jobs)}] {rel}/result{i}: {status}", flush=True)

    # Aggregate per benchmark group (directory holding the q* tasks), per top-level dir, and overall.
    groups = defaultdict(dict)
    for rel, rs in results.items():
        parts = rel.split(os.sep)
        groups[os.sep.join(parts[:-1]) or "."][rel] = rs
        if len(parts) > 2:
            groups[parts[0]][rel] = rs
    groups["overall"] = dict(results)

    summary = {"agent_args": agent_args, "n": args.n,
               "metrics": {g: aggregate(groups[g], args.n, args.k) for g in sorted(groups, key=_natural_key)}}
    with open(os.path.join(output, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    cols = [f"pass@{k}" for k in args.k] + ["success_rate_std", "avg_tool_calls", "avg_cost_usd"]
    print("\n" + f"{'group':<16}{'tasks':>6}" + "".join(f"{c:>18}" for c in cols))
    for g, m in summary["metrics"].items():
        print(f"{g:<16}{m['tasks']:>6}" + "".join(f"{str(m[c]):>18}" for c in cols))
    print(f"\nSummary written to {os.path.join(output, 'summary.json')}")


if __name__ == "__main__":
    main()
