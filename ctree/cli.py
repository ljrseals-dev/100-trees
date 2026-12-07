"""ctree CLI: route | run | eval | compare | bench | probe | learn | profile | sweep |
report | snapshot | compare-models | review | review-bench | portfolio | config."""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from dataclasses import asdict
from pathlib import Path

from .core import (
    ModelSpec, EvalPoint,
    classify, route, bandwidth_model, compare_specs,
    default_portfolio, load_config, portfolio_from_config, spec_from_config,
)
from .bench import MockClient, HTTPClient, CodingMockClient, make_probes, run_probes, summarize


def _print_route(r) -> None:
    print(f"primary:    {r.primary}" + (f"  (+ assist: {r.assist})" if r.assist else ""))
    print(f"fallbacks:  {', '.join(r.fallbacks) or '-'}")
    print(f"reason:     {r.reason}")
    print(f"confidence: {r.confidence:.2f}")
    print("contributions:")
    tools = sorted(r.breakdown.keys())
    for dim in sorted({k for b in r.breakdown.values() for k in b}):
        cells = [f"{t}={r.breakdown[t].get(dim, 0.0):+.2f}" for t in tools]
        print(f"  {dim:<10} " + " | ".join(cells))


def _print_eval(points: list[EvalPoint], spec: ModelSpec, hw: dict) -> None:
    print(f"model: {spec.name}  ({spec.active_params_b}B active / {spec.total_params_b}B total, "
          f"{spec.attn}{'/w'+str(spec.window) if spec.attn=='sliding' else ''})")
    print(f"ram: {hw['bw_ram_gbs']} GB/s   vram: {hw['bw_vram_gbs']} GB/s / "
          f"{hw['vram_gb']} GB   overlap={hw['overlap']}")
    print()
    print(f"{'ctx':>8} {'kv GB':>8} {'W GB/tok':>9} {'KV GB/tok':>10} {'tok/s':>8}  verdict")
    for p in points:
        print(f"{p.ctx:>8} {p.kv_gb:>8.2f} {p.weights_gb_per_token:>9.3f} "
              f"{p.kv_gb_per_token:>10.3f} {p.tok_s:>8.2f}  {p.verdict}")


def _kv(items: list[str]) -> dict[str, str]:
    out = {}
    for s in items:
        name, sep, val = s.partition("=")
        if not name or not sep:
            raise SystemExit(f"expected name=value, got {s!r}")
        out[name] = val
    return out


def _base_spec(a) -> ModelSpec:
    if getattr(a, "config", None):
        return spec_from_config(load_config(a.config), a.spec)
    return ModelSpec(name=a.spec)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ctree")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # route
    r = sub.add_parser("route", help="route a task")
    r.add_argument("task", nargs="+")
    r.add_argument("--explain", action="store_true")
    r.add_argument("--json", action="store_true")
    r.add_argument("--config")
    r.add_argument("--learn", default=None)

    # run
    rn = sub.add_parser("run", help="route and execute")
    rn.add_argument("task", nargs="+")
    rn.add_argument("--backend", default="mock")
    rn.add_argument("--model", default="local")
    rn.add_argument("--api-key")
    rn.add_argument("--config")
    rn.add_argument("--learn")
    rn.add_argument("--json", action="store_true")

    # eval
    e = sub.add_parser("eval", help="bandwidth/KV model at long context")
    e.add_argument("--spec", default="oss-moe-30b", help="model name in config")
    e.add_argument("--config")
    e.add_argument("--total-params-b", type=float)
    e.add_argument("--active-params-b", type=float)
    e.add_argument("--layers", type=int)
    e.add_argument("--kv-heads", type=int)
    e.add_argument("--head-dim", type=int)
    e.add_argument("--dtype-bytes", type=int)
    e.add_argument("--attn", choices=["mha", "gqa", "mqa", "mla", "sliding"])
    e.add_argument("--window", type=int)
    e.add_argument("--mla-factor", type=float)
    e.add_argument("--contexts", default="8192,32768,65536,131072")
    e.add_argument("--bw-ram-gbs", type=float, default=80.0)
    e.add_argument("--bw-vram-gbs", type=float, default=900.0)
    e.add_argument("--vram-gb", type=float, default=24.0)
    e.add_argument("--overlap", action="store_true")
    e.add_argument("--json", action="store_true")

    # compare
    c = sub.add_parser("compare", help="gqa vs mqa vs mla vs sliding")
    c.add_argument("--spec", default="oss-moe-30b")
    c.add_argument("--config")
    c.add_argument("--contexts", default="8192,32768,65536,131072")
    c.add_argument("--bw-ram-gbs", type=float, default=80.0)
    c.add_argument("--bw-vram-gbs", type=float, default=900.0)
    c.add_argument("--vram-gb", type=float, default=24.0)
    c.add_argument("--overlap", action="store_true")
    c.add_argument("--json", action="store_true")

    # bench
    b = sub.add_parser("bench", help="run probes against a backend")
    b.add_argument("--backend", default="mock", help="'mock' or http(s)://...")
    b.add_argument("--model", default="local")
    b.add_argument("--api-key", default=None)
    b.add_argument("--probes", default="needle,multihop,refactor")
    b.add_argument("--plugin", action="append", default=[], help="probe plugin .py (repeatable)")
    b.add_argument("--runs", type=int, default=3)
    b.add_argument("--max-tokens", type=int, default=64)
    b.add_argument("--json", action="store_true")

    # probe
    pr = sub.add_parser("probe", help="list probes / check a plugin loads")
    pr.add_argument("action", choices=["list", "add"])
    pr.add_argument("path", nargs="?")

    # learn
    ln = sub.add_parser("learn", help="fit learned multipliers from outcome log")
    ln.add_argument("--log", required=True)
    ln.add_argument("--out", default="ctree.learned.json")
    ln.add_argument("--prior-strength", type=float, default=2.0)
    ln.add_argument("--shrink", type=float, default=0.5)
    ln.add_argument("--min-count", type=int, default=3)

    # profile
    pf2 = sub.add_parser("profile", help="fit bandwidth from observed trace")
    pf2.add_argument("--trace", required=True)
    pf2.add_argument("--spec", default="oss-moe-30b")
    pf2.add_argument("--config")
    pf2.add_argument("--vram-gb", type=float, default=24.0)
    pf2.add_argument("--overlap", action="store_true")
    pf2.add_argument("--json", action="store_true")

    # sweep
    sw = sub.add_parser("sweep", help="spec x hardware grid")
    sw.add_argument("--spec", default="oss-moe-30b")
    sw.add_argument("--config")
    sw.add_argument("--contexts", default="8192,32768,65536,131072")
    sw.add_argument("--bw-ram", default="80,160,320")
    sw.add_argument("--bw-vram", default="800,1500,3000")
    sw.add_argument("--vram-gb", default="24,48,80")
    sw.add_argument("--min-tok-s", type=float, default=5.0)
    sw.add_argument("--json", action="store_true")

    # report
    rp = sub.add_parser("report", help="markdown report")
    rp.add_argument("--spec", default="oss-moe-30b")
    rp.add_argument("--config")
    rp.add_argument("--contexts", default="8192,32768,65536,131072")
    rp.add_argument("--bench-backend")
    rp.add_argument("--bench-model", default="local")
    rp.add_argument("--learned")
    rp.add_argument("--out", default="ctree-report.md")

    # snapshot
    sn = sub.add_parser("snapshot", help="save/diff eval snapshots")
    sn.add_argument("action", choices=["save", "diff"])
    sn.add_argument("--spec", default="oss-moe-30b")
    sn.add_argument("--config")
    sn.add_argument("--contexts", default="8192,32768,65536,131072")
    sn.add_argument("--path", required=True)
    sn.add_argument("--tol", type=float, default=0.05)
    sn.add_argument("--json", action="store_true")

    # compare-models
    cmp = sub.add_parser("compare-models",
                         help="paired head-to-head across 2-3 tools on coding suite")
    cmp.add_argument("--tool", action="append", required=True,
                     help="name=backend where backend is mock:perfect|mock:broken|mock:random|http(s)://...")
    cmp.add_argument("--model", action="append", default=[], help="name=model_id (HTTP)")
    cmp.add_argument("--windows", default="8192,32768,65536")
    cmp.add_argument("--runs", type=int, default=3)
    cmp.add_argument("--grade", choices=["structural", "exec"], default="structural")
    cmp.add_argument("--k", default="1,3,5")
    cmp.add_argument("--json", action="store_true")
    cmp.add_argument("--md")

    # review
    rv = sub.add_parser("review", help="author + independent reviewers + reconcile")
    rv.add_argument("task", nargs="+")
    rv.add_argument("--tool", action="append", default=[],
                    help="name=backend (name must match a portfolio tool); omit for mock")
    rv.add_argument("--model", action="append", default=[], help="name=model_id")
    rv.add_argument("--weight", action="append", default=[], help="name=float reviewer weight")
    rv.add_argument("--min-support", type=int, default=2)
    rv.add_argument("--exec", action="store_true", dest="run_tests",
                    help="run reviewer tests against the code (subprocess, trusted tasks only)")
    rv.add_argument("--config")
    rv.add_argument("--learn")
    rv.add_argument("--json", action="store_true")

    # review-bench
    rb = sub.add_parser("review-bench", help="seeded-bug eval: single vs multi-model review")
    rb.add_argument("--tool", action="append", required=True,
                    help="name=backend; backend is http(s)://... or mock[:tp:fp]; "
                         "name must match a portfolio tool (for cost)")
    rb.add_argument("--model", action="append", default=[], help="name=model_id")
    rb.add_argument("--runs", type=int, default=3)
    rb.add_argument("--tol", type=int, default=1, help="line tolerance when matching a bug")
    rb.add_argument("--json", action="store_true")
    rb.add_argument("--md")

    # portfolio
    pf = sub.add_parser("portfolio", help="show configured tools")
    pf.add_argument("--config")
    pf.add_argument("--json", action="store_true")

    # config
    cf = sub.add_parser("config", help="write an example config")
    cf.add_argument("path", nargs="?", default="ctree.toml")

    a = ap.parse_args(argv)

    if a.cmd == "route":
        portfolio = portfolio_from_config(load_config(a.config)) if a.config else None
        learned = None
        if a.learn:
            from . import learn as _learn
            learned = _learn.load(a.learn)
        task = classify(" ".join(a.task))
        res = route(task, portfolio, learned)
        if a.json:
            print(json.dumps(asdict(res), indent=2, default=str)); return 0
        _print_route(res)
        return 0

    if a.cmd == "run":
        from .runner import MockRunner, HTTPRunner, Orchestrator
        from . import learn as _learn
        learned = _learn.load(a.learn) if a.learn else None
        portfolio = portfolio_from_config(load_config(a.config)) if a.config else None
        if a.backend == "mock":
            runner = MockRunner()
        else:
            runner = HTTPRunner({n: HTTPClient(a.backend, a.model, a.api_key)
                                 for n in (portfolio or default_portfolio())})
        jr = Orchestrator(runner, portfolio, learned).run(classify(" ".join(a.task)))
        if a.json:
            print(json.dumps({
                "route": asdict(jr.route),
                "subtasks": [(lbl, tool, asdict(res)) for lbl, tool, res in jr.subtasks],
                "total_cost_usd": jr.total_cost_usd,
                "wall_ms": jr.wall_ms,
                "merged": jr.merged,
            }, indent=2, default=str)); return 0
        print(f"route: {jr.route.primary}" +
              (f" (+ {jr.route.assist})" if jr.route.assist else ""))
        for lbl, tool, res in jr.subtasks:
            print(f"\n--- {lbl} via {tool} ({res.latency_ms:.0f} ms, ${res.cost_usd:.4f}) ---")
            print(res.text)
        print(f"\nwall: {jr.wall_ms:.0f} ms   cost: ${jr.total_cost_usd:.4f}")
        return 0

    if a.cmd in {"eval", "compare"}:
        base = _base_spec(a)
        if a.cmd == "eval":
            for f in ("total_params_b", "active_params_b", "layers", "kv_heads",
                      "head_dim", "dtype_bytes", "attn", "window", "mla_factor"):
                v = getattr(a, f, None)
                if v is not None:
                    base = ModelSpec(**{**asdict(base), f: v})
        contexts = [int(x) for x in a.contexts.split(",")]
        hw = dict(bw_ram_gbs=a.bw_ram_gbs, bw_vram_gbs=a.bw_vram_gbs,
                  vram_gb=a.vram_gb, overlap=a.overlap)

        if a.cmd == "eval":
            points = [bandwidth_model(base, c_, **hw) for c_ in contexts]
            if a.json:
                print(json.dumps({"spec": asdict(base), "hw": hw,
                                  "points": [asdict(p) for p in points]}, indent=2))
                return 0
            _print_eval(points, base, hw)
            return 0

        table = compare_specs(base, contexts, **hw)
        if a.json:
            print(json.dumps({k: [asdict(p) for p in v] for k, v in table.items()}, indent=2))
            return 0
        print(f"{'ctx':>8} " + " ".join(f"{k:>10}" for k in table))
        for i, ctx in enumerate(contexts):
            row = " ".join(f"{table[k][i].tok_s:>10.2f}" for k in table)
            print(f"{ctx:>8} {row}")
        print("\ntok/s ceiling by attention variant (same active params / RAM).")
        return 0

    if a.cmd == "bench":
        from . import probes as _p
        if a.plugin:
            _p.load_plugins(a.plugin)
        client = MockClient() if a.backend == "mock" else HTTPClient(a.backend, a.model, a.api_key)
        probes = make_probes(a.probes.split(","))
        results = run_probes(client, probes, runs=a.runs, max_tokens=a.max_tokens)
        summary = summarize(results)
        if a.json:
            print(json.dumps(summary, indent=2))
            return 0
        print(f"{'probe':<10} {'ctx':>7} {'runs':>5} {'pass':>6} "
              f"{'p50 ms':>8} {'p95 ms':>8} {'tok/s':>7}")
        for row in summary["rows"]:
            print(f"{row['probe']:<10} {row['ctx']:>7} {row['runs']:>5} "
                  f"{row['pass_rate']:>6.2f} {row['lat_p50']:>8.1f} "
                  f"{row['lat_p95']:>8.1f} {row['tok_s_p50']:>7.2f}")
        return 0

    if a.cmd == "probe":
        from . import probes as _p
        if a.action == "list":
            print("\n".join(_p.list_probes())); return 0
        if not a.path:
            raise SystemExit("probe add needs a path")
        _p.load_plugins([a.path]); print(f"loaded {a.path}"); return 0

    if a.cmd == "learn":
        from . import learn as _learn
        model = _learn.fit(a.log, prior_strength=a.prior_strength,
                           shrink=a.shrink, min_count=a.min_count)
        _learn.save(model, a.out)
        print(f"wrote {a.out}  (n={model['n_outcomes']}, tools={list(model['multipliers'])})")
        return 0

    if a.cmd == "profile":
        from . import profile as _prof
        trace = json.loads(Path(a.trace).read_text())
        out = _prof.fit(trace, _base_spec(a), vram_gb=a.vram_gb, overlap=a.overlap)
        if a.json:
            print(json.dumps(out, indent=2)); return 0
        f = out["fit"]
        print(f"fitted: bw_ram={f['bw_ram_gbs']} GB/s   bw_vram={f['bw_vram_gbs']} GB/s "
              f"(log_mse={f['log_mse']})")
        for row in out["residuals"]:
            err = f"{row['log_err']:+.3f}" if row['log_err'] is not None else "n/a"
            print(f"  ctx={row['ctx']:>7}  obs={row['observed']:>7.2f}  "
                  f"pred={row['predicted']:>7.2f}  log_err={err}")
        return 0

    if a.cmd == "sweep":
        from . import sweep as _sw
        base = _base_spec(a)
        contexts = [int(x) for x in a.contexts.split(",")]
        hw_grid = [
            {"bw_ram_gbs": float(ram), "bw_vram_gbs": float(vram),
             "vram_gb": float(vgb), "overlap": False}
            for ram in a.bw_ram.split(",")
            for vram in a.bw_vram.split(",")
            for vgb in a.vram_gb.split(",")
        ]
        rows = _sw.sweep(_sw.default_specs(base), contexts, hw_grid, min_tok_s=a.min_tok_s)
        if a.json:
            print(json.dumps({"rows": rows, "survivors": _sw.survivors(rows)},
                             indent=2, default=str)); return 0
        passing = [x for x in rows if x["ok"]]
        print(f"{len(passing)}/{len(rows)} configs pass (min {a.min_tok_s} tok/s, KV in VRAM)")
        print(f"{'spec':<26} {'ctx':>7} {'ram':>5} {'vram':>6} {'vGB':>5} "
              f"{'kv GB':>7} {'tok/s':>7}")
        for x in sorted(passing, key=lambda x: (x["ctx"], -x["tok_s"]))[:40]:
            print(f"{x['spec']:<26} {x['ctx']:>7} {x['bw_ram_gbs']:>5.0f} "
                  f"{x['bw_vram_gbs']:>6.0f} {x['vram_gb']:>5.0f} "
                  f"{x['kv_gb']:>7.2f} {x['tok_s']:>7.2f}")
        return 0

    if a.cmd == "report":
        from . import report as _rep, sweep as _sw
        base = _base_spec(a)
        contexts = [int(x) for x in a.contexts.split(",")]
        points = [bandwidth_model(base, c_) for c_ in contexts]
        bench_summary = None
        if a.bench_backend:
            client = MockClient() if a.bench_backend == "mock" else HTTPClient(
                a.bench_backend, a.bench_model)
            ps = make_probes(["needle", "multihop", "refactor"])
            bench_summary = summarize(run_probes(client, ps, runs=2))
        learned = None
        if a.learned:
            from . import learn as _learn
            learned = _learn.load(a.learned)
        hw_grid = [{"bw_ram_gbs": 80, "bw_vram_gbs": 900, "vram_gb": 24},
                   {"bw_ram_gbs": 160, "bw_vram_gbs": 1500, "vram_gb": 48}]
        sweep_rows = _sw.sweep(_sw.default_specs(base), contexts, hw_grid)
        md = _rep.build(spec=asdict(base), eval_points=[asdict(p) for p in points],
                        bench_summary=bench_summary, sweep_rows=sweep_rows,
                        learned=learned)
        _rep.write(a.out, md)
        print(f"wrote {a.out}")
        return 0

    if a.cmd == "snapshot":
        from . import snapshot as _sn
        base = _base_spec(a)
        contexts = [int(x) for x in a.contexts.split(",")]
        cur = {"spec": asdict(base),
               "points": [asdict(bandwidth_model(base, c_)) for c_ in contexts]}
        if a.action == "save":
            _sn.save(cur, a.path); print(f"saved {a.path}"); return 0
        prev = _sn.load(a.path)
        rows = _sn.diff(prev, cur, tok_s_tol=a.tol)
        if a.json:
            print(json.dumps(rows, indent=2)); return 0
        bad = sum(1 for x in rows if x["status"] == "regression")
        print("ctx       status        prev     cur     delta")
        for x in rows:
            if x["status"] in ("new", "removed"):
                print(f"{x['ctx']:>7}   {x['status']}"); continue
            print(f"{x['ctx']:>7}   {x['status']:<12} {x['tok_s_prev']:>6.2f}  "
                  f"{x['tok_s_cur']:>6.2f}  {x['rel_delta']:+.2%}")
        return 0 if bad == 0 else 2

    if a.cmd == "compare-models":
        from .comparison import run_suite, build_report, to_markdown

        tool_specs = _kv(a.tool)
        if len(tool_specs) not in (2, 3):
            raise SystemExit("compare-models expects 2 or 3 --tool flags")
        model_ids = _kv(a.model)
        portfolio = default_portfolio()

        clients = {}
        for name, backend in tool_specs.items():
            if backend.startswith("mock:"):
                clients[name] = CodingMockClient(backend.split(":", 1)[1],
                                                 seed=zlib.crc32(name.encode()) & 0xffff)
            elif backend.startswith(("http://", "https://")):
                cl = HTTPClient(backend, model_ids.get(name, name))
                if name in portfolio:
                    cl.cost_in = portfolio[name].cost_in
                    cl.cost_out = portfolio[name].cost_out
                clients[name] = cl
            else:
                raise SystemExit(f"unknown backend {backend!r} for tool {name!r}")

        windows = [int(x) for x in a.windows.split(",")]
        k_values = [int(x) for x in a.k.split(",")]
        trials = run_suite(clients, windows, runs=a.runs, grade=a.grade)
        rep = build_report("coding", trials, windows, k_values)

        if a.json:
            print(json.dumps({
                "suite": rep.suite, "windows": rep.windows,
                "tools": {n: asdict(s) for n, s in rep.tools.items()},
                "pairs": [asdict(p) for p in rep.pairs],
                "bradley_terry": rep.bradley_terry,
                "pareto": rep.pareto,
            }, indent=2, default=str))
            return 0

        md = to_markdown(rep)
        if a.md:
            Path(a.md).write_text(md)
            print(f"wrote {a.md}")
        else:
            print(md)
        return 0

    if a.cmd == "review":
        from .review import run_review
        from .runner import MockRunner, HTTPRunner
        from . import learn as _learn

        portfolio = (portfolio_from_config(load_config(a.config))
                     if a.config else default_portfolio())
        learned = _learn.load(a.learn) if a.learn else None
        specs = _kv(a.tool)
        models = _kv(a.model)
        weights = {k: float(v) for k, v in _kv(a.weight).items()}

        if specs:
            clients = {}
            for name, url in specs.items():
                cl = HTTPClient(url, models.get(name, name))
                if name in portfolio:
                    cl.cost_in = portfolio[name].cost_in
                    cl.cost_out = portfolio[name].cost_out
                clients[name] = cl
            runner, reviewers = HTTPRunner(clients), list(specs)
        else:
            runner, reviewers = MockRunner(delay_ms=0), None

        out = run_review(runner, " ".join(a.task), portfolio=portfolio, learned=learned,
                         reviewers=reviewers, weights=weights,
                         min_support=a.min_support, run_tests=a.run_tests)
        if a.json:
            print(json.dumps(asdict(out), indent=2, default=str)); return 0
        print(f"author: {out.author_tool}   reviewers: {', '.join(out.reviewers) or '-'}")
        for n in out.notes:
            print(f"note: {n}")
        print(f"{len(out.findings)} raw findings -> {len(out.issues)} kept")
        for i in out.issues:
            tag = " [test-confirmed]" if i.confirmed else ""
            print(f"- {i.severity.upper()} {i.file}:{i.line} {i.claim} "
                  f"(by {', '.join(i.reviewers)}){tag}")
        print(f"\nwall: {out.wall_ms:.0f} ms   cost: ${out.total_cost_usd:.4f}")
        return 0

    if a.cmd == "review-bench":
        from .reviewbench import (CASES, SeededMockReviewer, collect, evaluate,
                                  to_markdown as rb_md, to_json)
        specs = _kv(a.tool)
        models = _kv(a.model)
        if len(specs) < 2:
            raise SystemExit("review-bench needs at least 2 --tool flags")
        portfolio = default_portfolio()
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
        data = collect(clients, CASES, runs=a.runs, portfolio=portfolio)
        scores = evaluate(data, CASES, list(clients), a.runs, tol=a.tol)
        if a.json:
            print(to_json(scores)); return 0
        md = rb_md(scores, a.runs, a.tol)
        if a.md:
            Path(a.md).write_text(md); print(f"wrote {a.md}")
        else:
            print(md)
        return 0

    if a.cmd == "portfolio":
        portfolio = default_portfolio() if not a.config else portfolio_from_config(load_config(a.config))
        if a.json:
            print(json.dumps({k: asdict(v) for k, v in portfolio.items()}, indent=2)); return 0
        print(f"{'tool':<14} {'code':>5} {'rsrch':>6} {'artfct':>7} {'img':>4} "
              f"{'$/in':>6} {'$/out':>6} {'p50 ms':>7} {'max_ctx':>8}")
        for t in portfolio.values():
            print(f"{t.name:<14} {t.code:>5.2f} {t.research:>6.2f} {t.artifacts:>7.2f} "
                  f"{t.image_gen:>4.1f} {t.cost_in:>6.2f} {t.cost_out:>6.2f} "
                  f"{t.latency_ms:>7.0f} {t.max_ctx:>8}")
        return 0

    if a.cmd == "config":
        template = Path(__file__).parent / "config.example.toml"
        Path(a.path).write_text(template.read_text())
        print(f"wrote {a.path}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
