# AgentDRC

[![arXiv](https://img.shields.io/badge/arXiv-2611.31876-b31b1b.svg)](https://arxiv.org/abs/2611.31876)

Code and benchmark for our paper: **[arXiv:2611.31876](https://arxiv.org/abs/2611.31876)**.

LLM agents that fix **Design Rule Check (DRC) violations** in GDS layouts, plus a benchmark
for evaluating them. Each agent reads a DRC report, inspects the layout through
[KLayout](https://www.klayout.de/)-backed tools, edits the geometry, and re-runs DRC to check the fix.
The technology is the open-source [ASAP7](https://github.com/The-OpenROAD-Project/asap7) 7 nm PDK.

```
DRC report ──► agent ──► query_with_pts ──► move_cell / change_shape / add_shape ──► query_drc_report ──► …
                 ▲                                                                         │
                 └───────────────────────────── observe / act / verify ◄───────────────────┘
```

## Repository layout

```
agentdrc/
├── agentdrc/
│   ├── run.py               # CLI: run one agent on one task
│   ├── llm.py               # model providers, retries, token/cost tracking
│   ├── tool_node.py         # process-isolated tool execution (text + vision results)
│   ├── prompts.py           # every prompt in one place
│   ├── agents/
│   │   ├── react.py             # single-agent ReAct baseline
│   │   ├── planner_checker.py   # planner → checker baseline
│   │   └── mas.py               # multi-agent system (+ ablation switches)
│   └── tools/               # KLayout tools exposed to the LLM
│       ├── query_with_pts.py        # inspect shapes around an error (3 zoom levels)
│       ├── vision_query_with_pts.py # same, plus rendered layout images
│       ├── move_cell.py / change_shape.py / add_shape.py
│       ├── query_drc_report.py      # run DRC / page through the report
│       └── klayout/                 # ASAP7 DRC deck (.lydrc) and layer properties (.lyp)
├── eval/
│   ├── run_eval.py          # parallel benchmark runner, pass@k
│   └── count_drc_errors.py  # KLayout script used to verify the final layout
└── benchmark/               # 53 tasks: prompt.txt + top_cell.gds + info.json
```

## Agents

| `--agent` | Description |
|---|---|
| `react` | One LLM in a ReAct loop with the five tools. |
| `planner_checker` | A planner proposes the next tool call; a checker reviews it, corrects it if needed, and runs it. |
| `mas` (default) | Multi-agent system. **Planner** proposes an action. After a `query_with_pts` observation, **context select** keeps the ≤4 relevant shapes and **geometric summary** turns them into bounding boxes, relative positions and spacings. The **checker** then uses this geometry to correct the direction and amount of the planned edit before running it. |

Ablations of `mas`: `--no_planner`, `--no_context_select`, `--no_geo_summary`, and `--flat_context`
(the query output loses its level structure and proximity ordering, and shapes are shuffled).
Any agent can take `--vision`, which adds rendered images of the queried region to `query_with_pts` results.

## Tools

| Tool | Purpose |
|---|---|
| `query_with_pts` | Given the error location from the DRC report, list the shapes directly involved (level 1), the shapes inside their bounding box (level 2), and the nearest neighbours outside it (level 3), ordered by proximity. |
| `move_cell` | Move a cell instance found by a query. |
| `change_shape` | Reshape or delete a box, polygon or path found by a query. |
| `add_shape` | Add a new box, polygon or path on a layer. |
| `query_drc_report` | Run the ASAP7 DRC deck on a GDS file, or page through the last report. |

Edits are written to `./modified.gds` and DRC reports to `./report.lyrdb`, both relative to the working directory.

## Installation

Requirements: Python ≥ 3.10 and KLayout (tested with 0.30) with the `klayout` binary on `PATH`
(the tools generate scripts and run them with `klayout -b -r`).

```bash
git clone https://github.com/pengjas/agentdrc.git && cd agentdrc
pip install -r requirements.txt
cp .env.example .env    # fill in the credentials for your provider, then:
set -a && source .env && set +a
```

## Model providers

| `--provider` | Models | Credentials |
|---|---|---|
| `openai` | e.g. `gpt-5-mini` (default) | `OPENAI_API_KEY` |
| `google` | Gemini on Vertex AI, e.g. `gemini-3-flash-preview` | `gcloud auth application-default login` + `GOOGLE_CLOUD_PROJECT` |
| `vertex_maas` | Vertex AI Model-as-a-Service, e.g. `deepseek-ai/deepseek-v3.1-maas`, `qwen/qwen3-next-80b-a3b-instruct-maas` | same as `google` |
| `openai_compatible` | Any OpenAI-compatible server, e.g. vLLM serving Qwen3 or Llama 3.1 | `--base_url`, optional `OPENAI_COMPATIBLE_API_KEY` |

API keys are only read from environment variables; none are stored in the repository.
For local open models the agent also recovers tool calls written as `<tool_call>` text
and list arguments sent as strings.

Example with vLLM:

```bash
vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507 --enable-auto-tool-choice --tool-call-parser hermes --port 8000
python -m agentdrc.run ... --provider openai_compatible --base_url http://localhost:8000/v1 \
    --model Qwen/Qwen3-30B-A3B-Instruct-2507
```

## Quick start: one task

Each task's prompt refers to its layout as `./top_cell.gds`, so run the agent inside a copy of the task directory:

```bash
cp -r benchmark/L1/level1/q1 /tmp/q1 && cd /tmp/q1
PYTHONPATH=/path/to/agentdrc python -m agentdrc.run --drc_rpt_path prompt.txt \
    --agent mas --provider openai --model gpt-5-mini --iterations 10
```

The run ends with `AGENT RUN COMPLETE. TOTAL TOOL CALLS: N`. Token usage and estimated cost are written to `cost.json`.

## Evaluating on the benchmark

```bash
python eval/run_eval.py --benchmark benchmark/L1 benchmark/L2 --output results/mas_gpt5mini \
    --n 10 --k 1 5 --parallel 8 \
    -- --agent mas --provider openai --model gpt-5-mini --iterations 10
```

Everything after `--` is passed to `agentdrc.run`. Each attempt runs in a private sandbox copy of
its task. Afterwards the harness **re-runs the DRC deck on the agent's `modified.gds`**, and the attempt
counts as a success only if no violations remain. For every attempt, `results/<task>/result<i>/` keeps the agent log,
the modified GDS, both DRC reports, the generated KLayout scripts and `result.json`.

`summary.json` reports, per difficulty level, per benchmark (L1, L2) and overall:
pass@k (unbiased estimator), the mean and std of the per-task success rate, average tool calls
(over all attempts and over successful ones), and token usage and cost.
Attempts that already have a `result.json` are skipped, so an interrupted run can be resumed by running the same command again.

Example ablation run:

```bash
python eval/run_eval.py --output results/mas_no_geo -- --agent mas --no_geo_summary
```

## Benchmark

53 ASAP7 tasks, each containing:

* `prompt.txt` – the initial DRC report (rule, description, error geometry) shown to the agent
* `top_cell.gds` – the layout with the injected violation(s)
* `info.json` – metadata (`init_errors_num`, `error_type`, `init_cell_name`, `steps_by_human`, …)

| Set | Level | Tasks | Description |
|---|---|---:|---|
| **L1** – synthetic layouts | level1 | 21 | Single-step fixes that need no context (width, spacing, area, enclosure, …). |
| | level2 | 6 | Light reasoning over a handful of neighbouring shapes. |
| | level3 | 3 | Simple errors injected into DRC-clean real circuits; the challenge is the large number of surrounding shapes. |
| **L2** – real circuit layouts | level1 | 10 | Direct fixes guided by the DRC report. |
| | level2 | 10 | Multi-layer fixes: changing one layer requires coordinated edits on connected layers (e.g. M1/V1/M2). |
| | level3 | 3 | Exploratory fixes: the report does not indicate how to resolve the violation. |

To add a task, create a directory containing `top_cell.gds` and a `prompt.txt` that starts with
`the input gds file is ./top_cell.gds` followed by the DRC report, formatted like the existing tasks.
`query_drc_report` prints reports in this format.
