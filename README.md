# ctree

**ctree** routes coding and mixed-media tasks across configured tools, runs benchmark
suites, and compares tool performance using paired statistical methods. It also
includes a hardware-aware model for estimating transformer KV-cache memory and
bandwidth limits.

The package is an early-stage research and engineering tool. Results are estimates
or benchmark observations, not guarantees of model quality or production capacity.

## Capabilities

| Area | Commands / modules | Purpose |
|---|---|---|
| Task routing | `route`, `run`, `ctree.core`, `ctree.runner` | Classify a task, select a primary tool, and optionally split image and code work |
| Hardware estimates | `eval`, `compare`, `profile`, `sweep` | Estimate KV-cache size and bandwidth-limited token throughput across contexts and hardware |
| Regression tracking | `snapshot` | Save evaluation results and compare later runs |
| Backend probes | `bench`, `probe` | Run needle, multihop, refactor, and faithfulness probes |
| Paired comparisons | `compare-models` | Compare two or three tools on a coding suite using paired statistics |
| Review experiments | `review`, `review-bench` | Collect independent code-review findings and evaluate reviewer ensembles |
| Outcome learning | `learn` | Fit per-tool, per-feature multipliers from a local outcome log |
| Reporting | `report` | Combine evaluation, benchmark, sweep, and learned-routing results |

## Requirements

- Python 3.10 or newer
- No mandatory runtime dependencies for the core package
- `httpx` for HTTP-compatible model backends
- `pytest` for the test suite

## Install

Clone the repository and install the development extras:

```bash
git clone https://github.com/ljrseals-dev/100-trees.git
cd 100-trees
python -m pip install -e ".[dev]"
```

For HTTP backends without the test tools:

```bash
python -m pip install -e ".[http]"
```

## Quick start

The mock backend keeps the first run local and does not require model credentials:

```bash
ctree route "refactor this Python package and add tests"
ctree compare-models \
  --tool good=mock:perfect \
  --tool bad=mock:broken \
  --windows 1024 \
  --runs 3
ctree review-bench \
  --tool claude-code=mock:0.9:0.3 \
  --tool codex=mock:0.7:0.3 \
  --tool oss-moe=mock:0.5:0.3 \
  --runs 20
```

An OpenAI-compatible chat-completions endpoint can be used for HTTP-backed
experiments (for example, a locally hosted vLLM, llama.cpp server, or Ollama
endpoint):

```bash
ctree compare-models \
  --tool local-a=http://localhost:8001 \
  --tool local-b=http://localhost:8002 \
  --model local-a=model-a \
  --model local-b=model-b \
  --runs 1
```

Use only endpoints and credentials you control. Do not put API keys in source
control or command histories.

## Commands

Run `ctree --help` for the full command list and `ctree <command> --help` for
command-specific options.

| Command | Description |
|---|---|
| `route` | Classify a task and show the selected route |
| `run` | Execute a task through the configured runner |
| `eval` | Estimate throughput for one model specification |
| `compare` | Compare GQA, MQA, MLA, and sliding-window attention variants |
| `profile` | Fit RAM and VRAM bandwidth values to an observed trace |
| `sweep` | Evaluate specification and hardware combinations |
| `snapshot` | Save an evaluation snapshot or diff it against a later run |
| `bench` | Run registered backend probes |
| `probe` | List or load probe plugins |
| `compare-models` | Run paired coding-task comparisons |
| `review` | Run an author/reviewer/reconciliation workflow |
| `review-bench` | Evaluate seeded-bug reviewer performance |
| `learn` | Fit routing multipliers from recorded outcomes |
| `report` | Write a Markdown report |
| `portfolio` | Display the configured tool portfolio |
| `config` | Write an example TOML configuration |

## Repository layout

```text
ctree/
  core.py          task classification, routing, KV-cache and bandwidth model
  runner.py        mock/HTTP runners and split-route orchestration
  cli.py           command-line interface
  bench.py         backend clients and probe execution
  probes.py        probe registry and plugin loading
  coding.py        coding task bank and grading
  comparison.py    paired tool comparisons and statistical reports
  stats.py         statistical primitives
  profile.py       bandwidth fitting
  sweep.py         model/hardware parameter sweep
  snapshot.py      evaluation snapshot storage and diff
  review.py        finding parsing, reconciliation, and review workflow
  reviewbench.py   seeded-bug review evaluation
  learn.py         outcome-log fitting
  report.py        Markdown report builder
tests/             module-level tests
docs/              design and evaluation notes
```

## Implementation status

The routing and bandwidth core and the independent review workflow now have
implementations in `ctree/core.py` and `ctree/review.py`. The core includes
keyword-based task classification, capability-weighted routing, optional learned
multipliers, TOML configuration, KV-cache sizing, and a simplified decode
bandwidth estimate. The review workflow includes structured finding parsing,
same-file/near-line reconciliation, and an opt-in, time-limited reviewer-test
subprocess.

These implementations are newly written and still require CI verification.
A test file being present is not evidence that it passes; consult the pull request
checks before treating the branch as validated.

## Safety and interpretation

- `compare-models --grade exec` and `review --exec` can execute model-generated
  code or reviewer-supplied test commands in subprocesses. A timeout is not a
  security sandbox. Use disposable, isolated environments for untrusted code.
- HTTP backends can send task prompts and source code to the configured endpoint.
  Review the endpoint's data-handling policy before sending private material.
- ctree does not provide a secure execution sandbox, guarantee model correctness,
  or make routing decisions authoritative.
- KV-cache and bandwidth outputs are simplified estimates. Actual throughput also
  depends on kernels, batching, quantization, cache layout, scheduler behavior,
  and hardware utilization.
- Benchmark outcomes depend on the task set, grader, model versions, prompts,
  sampling settings, and run count. Report these conditions alongside results.
- ctree does not send telemetry. Outcome logs and snapshots are local files
  explicitly supplied or created by the operator.

## Known limitations

- `review-bench` uses a small seeded set of bugs and clean snippets. Treat it as
  a harness check and comparative signal, not a representative benchmark.
- Repeated deterministic model calls at temperature zero do not provide
  independent samples.
- Statistical summaries are only as representative as the paired task set and
  experimental controls.
- Routing is heuristic and only as useful as the configured capability scores.
- The bandwidth model is a deliberately simplified estimate; it does not model
  batching, multiple concurrent sequences, quantization-specific cache formats,
  or device-specific kernel behavior.
- Reviewer consensus can miss defects or agree on false positives. Review output
  is advisory and must be checked by a human.

## License

MIT. See [LICENSE](LICENSE).
