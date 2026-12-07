# ctree

Route tasks across coding tools (Claude Code, Codex, a local MoE model) and
benchmark them against each other with paired statistics.

> **Status: early.** `core.py` (routing and bandwidth model) and `review.py`
> are placeholder stubs in this snapshot. See [Status](#status).

## What it does

| command | purpose |
|---|---|
| `route` / `run` | pick a tool (or a split across two) for a task and execute it |
| `eval` / `compare` / `sweep` | KV-cache and bandwidth model: tokens/s ceiling by context length and attention type |
| `profile` | fit RAM/VRAM bandwidth from an observed trace |
| `snapshot` | save and diff eval results as a regression guard |
| `bench` / `probe` | needle, multihop, refactor and faithfulness probes against a backend |
| `compare-models` | paired head-to-head of 2-3 tools on a coding suite (McNemar, bootstrap, Bradley-Terry, Pareto) |
| `review` | author plus independent reviewers, reconciled by agreement |
| `review-bench` | seeded-bug eval: does N-model review beat one reviewer, per dollar? |
| `learn` | fit per-tool, per-feature multipliers from an outcome log |
| `report` | markdown report combining the above |

## Install

```bash
git clone https://github.com/<you>/ctree && cd ctree
pip install -e ".[dev]"
pytest -q
```

Python 3.10+. The core has no dependencies; `httpx` is needed only for HTTP backends.

## Quick start (mock backends, no network)

```bash
ctree compare-models --tool good=mock:perfect --tool bad=mock:broken --windows 1024 --runs 3
ctree review-bench --tool claude-code=mock:0.9:0.3 --tool codex=mock:0.7:0.3 \
                   --tool oss-moe=mock:0.5:0.3 --runs 20
```

Real backends: pass any OpenAI-compatible `/v1/chat/completions` URL
(vLLM, llama.cpp server, Ollama):

```bash
ctree compare-models --tool a=http://localhost:8001 --tool b=http://localhost:8002 \
                     --model a=model-a --model b=model-b --runs 1
```

## Layout

```
ctree/
  stats.py        Wilson, exact McNemar, paired bootstrap, pass@k, Bradley-Terry, Pareto
  coding.py       coding task bank, structural and execution grading
  comparison.py   paired multi-tool comparison and markdown report
  bench.py        mock and HTTP clients, probe runner
  probes.py       probe registry and plugin loading
  learn.py        outcome log to Beta-smoothed multipliers
  runner.py       runners and split-route orchestration
  profile.py      bandwidth fitting
  sweep.py        spec x hardware grid
  snapshot.py     eval snapshots and diffs
  report.py       markdown report builder
  reviewbench.py  seeded-bug review evaluation
  cli.py          command line entry point
  core.py         STUB: routing and bandwidth model
  review.py       STUB: review and reconcile
tests/            one file per module
docs/review-bench.md
```

## Status

- `core.py` and `review.py` are stubs that declare the names the rest of the package
  imports. Replace them with the real implementations. Tests that need real routing
  or bandwidth logic (`test_core`, `test_profile`, `test_sweep`, `test_runner`,
  `test_snapshot`, parts of `test_cli`) will fail until you do.
- The package was assembled from pasted source and has **not been run end to end**.
  Run `pytest -q` and fix anything that surfaces.

## Safety notes

- `compare-models --grade exec` and `review --exec` run model-generated code in a
  subprocess with a timeout. That is not a sandbox. Use trusted tasks or run it in a container.
- `ctree` writes no telemetry. Outcome logs are local files you create.

## Known limits

- `review-bench` uses 13 hand-seeded bugs and 4 clean snippets. Treat results as a harness
  check and a relative signal, not a benchmark. Add cases from bugs you have shipped.
- Real models at temperature 0 repeat themselves, so `--runs > 1` adds no information.
- `mcnemar_exact` uses exact integers; very large discordant counts (n above roughly 1000)
  can overflow the float division.

## License

MIT
