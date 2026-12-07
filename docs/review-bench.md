# ctree review-bench: wiring

Needs `ctree/review.py` from the previous drop, plus `ctree/stats.py` from the
compare-models drop (for `mcnemar_exact`). Drop `reviewbench.py` into `ctree/`
and `test_reviewbench.py` into `tests/`.

## ctree/cli.py: subparser

```python
    rb = sub.add_parser("review-bench", help="seeded-bug eval: single vs multi-model review")
    rb.add_argument("--tool", action="append", required=True,
                    help="name=backend; backend is http(s)://... or mock[:tp:fp]; "
                         "name must match a portfolio tool (for cost)")
    rb.add_argument("--model", action="append", default=[], help="name=model_id")
    rb.add_argument("--runs", type=int, default=3)
    rb.add_argument("--tol", type=int, default=1, help="line tolerance when matching a bug")
    rb.add_argument("--json", action="store_true")
    rb.add_argument("--md")
```

## ctree/cli.py: handler (before the final `return 1`)

```python
    if a.cmd == "review-bench":
        from .reviewbench import (CASES, SeededMockReviewer, collect, evaluate,
                                  to_markdown, to_json)
        specs = {s.partition("=")[0]: s.partition("=")[2] for s in a.tool}
        models = {s.partition("=")[0]: s.partition("=")[2] for s in a.model}
        if len(specs) < 2:
            raise SystemExit("review-bench needs at least 2 --tool flags")
        clients = {}
        for slot, (name, backend) in enumerate(specs.items()):
            if backend.startswith("mock"):
                parts = backend.split(":")
                tp = float(parts[1]) if len(parts) > 1 else 0.8
                fp = float(parts[2]) if len(parts) > 2 else 0.3
                clients[name] = SeededMockReviewer(tp, fp, seed=slot + 1, slot=slot)
            elif backend.startswith(("http://", "https://")):
                clients[name] = HTTPClient(backend, models.get(name, name))
            else:
                raise SystemExit(f"unknown backend {backend!r} for {name!r}")
        runs = a.runs
        data = collect(clients, CASES, runs=runs)
        scores = evaluate(data, CASES, list(clients), runs, tol=a.tol)
        if a.json:
            print(to_json(scores)); return 0
        md = to_markdown(scores, runs, a.tol)
        if a.md:
            Path(a.md).write_text(md); print(f"wrote {a.md}")
        else:
            print(md)
        return 0
```

## Usage

```bash
# self-test the harness: known-skill mock reviewers
ctree review-bench \
  --tool claude-code=mock:0.9:0.3 \
  --tool codex=mock:0.7:0.3 \
  --tool oss-moe=mock:0.5:0.3 \
  --runs 20

# real (temperature is 0.0, so use --runs 1)
ctree review-bench \
  --tool claude-code=http://localhost:8001 \
  --tool codex=http://localhost:8002 \
  --tool oss-moe=http://localhost:8003 \
  --model claude-code=claude-sonnet-4-6 --model codex=gpt-5 --model oss-moe=oss-moe-30b \
  --runs 1 --md review-bench.md
```

## Reading the table

- `X@1` is any reviewer flags it; `X@2` needs two reviewers; `X@3` is unanimous.
- `@N` is a quorum *within the listed tools*: `A+B@2` means both must agree, while `A+B+C@2` is a 2-of-3 quorum.
- Recall is the share of seeded-bug trials caught. FP/clean is spurious issues per clean snippet.
- `$/catch` is total cost divided by bugs caught, which is the number that decides if the extra reviewers pay off.
- The last section runs a paired McNemar test of the top condition against the best single reviewer.

## Limits

- 13 bugs and 4 clean snippets, all generic and hand-seeded: add cases from bugs you have actually shipped (put `# CASE: id` on line 1, give the buggy line number) before trusting results.
- Matching is by line only, within `--tol`; the file name is ignored.
- Real models at temperature 0 repeat themselves, so more runs add no information.
