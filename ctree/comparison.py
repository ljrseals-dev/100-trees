"""Paired head-to-head comparison for 2 or 3 tools on a coding suite."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from .stats import wilson, mcnemar_exact, bootstrap_diff, pareto_front, bradley_terry, pass_at_k
from .coding import CodingTask, TASKS, build_prompt, grade_execute

@dataclass
class TrialResult:
    tool: str
    probe: str
    category: str
    window: int
    run: int
    passed: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float = 0.0

@dataclass
class ToolSummary:
    tool: str
    n: int
    pass_rate: float
    pass_ci: tuple[float, float]
    pass_at_k: dict[int, float]
    mean_latency_ms: float
    p95_latency_ms: float
    mean_tok_s: float
    cost_per_pass_usd: float
    per_window: dict[int, dict]
    per_category: dict[str, dict]

@dataclass
class PairComparison:
    a: str
    b: str
    n_paired: int
    a_pass_b_fail: int
    a_fail_b_pass: int
    mcnemar_p: float
    pass_rate_diff: float
    pass_rate_diff_ci: tuple[float, float]
    latency_diff_ms: float
    latency_diff_ci: tuple[float, float]
    winner: str | None
    significant: bool

@dataclass
class ComparisonReport:
    suite: str
    windows: list[int]
    tools: dict[str, ToolSummary]
    pairs: list[PairComparison]
    bradley_terry: dict[str, float]
    pareto: list[str]

def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    return s[max(0, min(len(s) - 1, int(round(q * (len(s) - 1)))))]

def run_suite(
    clients: dict[str, object],
    windows: list[int],
    *,
    tasks: list[CodingTask] | None = None,
    runs: int = 3,
    grade: str = "structural",
) -> dict[str, list[TrialResult]]:
    tasks = tasks or TASKS
    out: dict[str, list[TrialResult]] = {n: [] for n in clients}
    for task in tasks:
        for w in windows:
            prompt = build_prompt(task, w)
            for name, client in clients.items():
                for run in range(runs):
                    c = client.complete(prompt)
                    passed = (
                        grade_execute(task, c.text) if grade == "exec"
                        else task.grade_structural(c.text)
                    )
                    cost = 0.0
                    if hasattr(client, "cost_in") and hasattr(client, "cost_out"):
                        cost = (c.prompt_tokens * client.cost_in
                                + c.completion_tokens * client.cost_out) / 1e6
                    out[name].append(TrialResult(
                        tool=name, probe=task.task_id, category=task.category,
                        window=w, run=run, passed=passed,
                        latency_ms=c.latency_ms,
                        prompt_tokens=c.prompt_tokens,
                        completion_tokens=c.completion_tokens,
                        cost_usd=cost,
                    ))
    return out

def summarize_tool(tool: str, trials: list[TrialResult], k_values: list[int]) -> ToolSummary:
    n = len(trials)
    passes = sum(t.passed for t in trials)
    ci = wilson(passes, n)
    lats = [t.latency_ms for t in trials]
    tps = [t.completion_tokens / max(t.latency_ms / 1000.0, 1e-6) for t in trials]
    cost = sum(t.cost_usd for t in trials)

    per_window = {}
    for w in sorted({t.window for t in trials}):
        wt = [t for t in trials if t.window == w]
        wk = sum(t.passed for t in wt)
        c = wilson(wk, len(wt))
        per_window[w] = {"n": len(wt), "pass_rate": c["p"], "lo": c["lo"], "hi": c["hi"]}

    per_cat: dict[str, dict] = {}
    for t in trials:
        b = per_cat.setdefault(t.category, {"n": 0, "k": 0})
        b["n"] += 1
        b["k"] += int(t.passed)
    for b in per_cat.values():
        b["pass_rate"] = b["k"] / b["n"] if b["n"] else 0.0

    groups: dict[tuple[str, int], list[bool]] = {}
    for t in trials:
        groups.setdefault((t.probe, t.window), []).append(t.passed)
    pass_at = {}
    for k in k_values:
        vals = [pass_at_k(len(o), sum(o), k) for o in groups.values()]
        pass_at[k] = sum(vals) / len(vals) if vals else 0.0

    return ToolSummary(
        tool=tool, n=n, pass_rate=ci["p"], pass_ci=(ci["lo"], ci["hi"]),
        pass_at_k=pass_at,
        mean_latency_ms=sum(lats) / n if n else 0.0,
        p95_latency_ms=_pct(lats, 0.95),
        mean_tok_s=sum(tps) / n if n else 0.0,
        cost_per_pass_usd=(cost / passes) if passes else float("inf"),
        per_window=per_window, per_category=per_cat,
    )

def compare_pair(a: str, b: str,
                 ta: list[TrialResult], tb: list[TrialResult]) -> PairComparison:
    key = lambda t: (t.probe, t.window, t.run)
    ma = {key(t): t for t in ta}
    mb = {key(t): t for t in tb}
    shared = sorted(set(ma) & set(mb))
    af = sum(1 for k in shared if ma[k].passed and not mb[k].passed)
    bf = sum(1 for k in shared if not ma[k].passed and mb[k].passed)
    p = mcnemar_exact(af, bf)

    pr = bootstrap_diff([(float(ma[k].passed), float(mb[k].passed)) for k in shared]) if shared \
         else {"mean_diff": 0.0, "lo": 0.0, "hi": 0.0, "p_two_sided": 1.0}
    lat = bootstrap_diff([(ma[k].latency_ms, mb[k].latency_ms) for k in shared]) if shared \
          else {"mean_diff": 0.0, "lo": 0.0, "hi": 0.0}

    if abs(pr["mean_diff"]) < 1e-9:
        winner = None
    else:
        winner = a if pr["mean_diff"] > 0 else b

    return PairComparison(
        a=a, b=b, n_paired=len(shared),
        a_pass_b_fail=af, a_fail_b_pass=bf,
        mcnemar_p=p,
        pass_rate_diff=pr["mean_diff"],
        pass_rate_diff_ci=(pr["lo"], pr["hi"]),
        latency_diff_ms=lat["mean_diff"],
        latency_diff_ci=(lat["lo"], lat["hi"]),
        winner=winner if p < 0.05 else None,
        significant=p < 0.05,
    )

def build_report(suite: str, trials: dict[str, list[TrialResult]],
                 windows: list[int], k_values: list[int] = (1, 3, 5)) -> ComparisonReport:
    summaries = {n: summarize_tool(n, ts, list(k_values)) for n, ts in trials.items()}
    pairs = [compare_pair(a, b, trials[a], trials[b])
             for a, b in combinations(sorted(trials), 2)]

    bt: dict[str, float] = {}
    if len(trials) >= 2:
        wins: dict[tuple[str, str], int] = {}
        for pc in pairs:
            if pc.a_pass_b_fail > 0:
                wins[(pc.a, pc.b)] = wins.get((pc.a, pc.b), 0) + pc.a_pass_b_fail
            if pc.a_fail_b_pass > 0:
                wins[(pc.b, pc.a)] = wins.get((pc.b, pc.a), 0) + pc.a_fail_b_pass
        bt = bradley_terry(wins, list(trials))

    rows = [{"tool": t, "pass_rate": s.pass_rate,
             "cost_per_pass_usd": s.cost_per_pass_usd,
             "mean_latency_ms": s.mean_latency_ms}
            for t, s in summaries.items()]
    front = {r["tool"] for r in pareto_front(rows,
        minimize=["cost_per_pass_usd", "mean_latency_ms"], maximize=["pass_rate"])}

    return ComparisonReport(
        suite=suite, windows=list(windows), tools=summaries,
        pairs=pairs, bradley_terry=bt, pareto=sorted(front),
    )

def to_markdown(r: ComparisonReport) -> str:
    lines = [f"# {r.suite} comparison", "", "## Summary", "",
             "| tool | n | pass@1 | 95% CI | pass@3 | pass@5 | mean lat ms | p95 ms | $/pass |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, s in r.tools.items():
        ci = f"{s.pass_ci[0]:.3f}–{s.pass_ci[1]:.3f}"
        cpp = f"{s.cost_per_pass_usd:.4f}" if s.cost_per_pass_usd != float("inf") else "—"
        lines.append(
            f"| {name} | {s.n} | {s.pass_rate:.3f} | {ci} | "
            f"{s.pass_at_k.get(3, 0):.3f} | {s.pass_at_k.get(5, 0):.3f} | "
            f"{s.mean_latency_ms:.0f} | {s.p95_latency_ms:.0f} | {cpp} |"
        )
    if r.pairs:
        lines += ["", "## Head-to-head", "",
                  "| a | b | n | a>b | b>a | McNemar p | pass diff | 95% CI | winner | sig |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for p in r.pairs:
            ci = f"{p.pass_rate_diff_ci[0]:+.3f} to {p.pass_rate_diff_ci[1]:+.3f}"
            lines.append(
                f"| {p.a} | {p.b} | {p.n_paired} | {p.a_pass_b_fail} | {p.a_fail_b_pass} | "
                f"{p.mcnemar_p:.4f} | {p.pass_rate_diff:+.3f} | {ci} | "
                f"{p.winner or '—'} | {'yes' if p.significant else 'no'} |"
            )
    if r.bradley_terry:
        lines += ["", "## Bradley-Terry ratings", ""]
        for name, rating in sorted(r.bradley_terry.items(), key=lambda kv: -kv[1]):
            lines.append(f"- **{name}**: {rating:.3f}")
    lines += ["", "## Pareto front (quality ↑, cost ↓, latency ↓)", ""]
    for name in r.pareto:
        lines.append(f"- {name}")

    lines += ["", "## Per-window pass rate", ""]
    tools = list(r.tools)
    lines += ["| window | " + " | ".join(tools) + " |",
              "|---|" + "---|" * len(tools)]
    for w in r.windows:
        cells = []
        for t in tools:
            pw = r.tools[t].per_window.get(w)
            cells.append(f"{pw['pass_rate']:.3f}" if pw else "—")
        lines.append(f"| {w} | " + " | ".join(cells) + " |")

    lines += ["", "## Per-category pass rate", ""]
    cats = sorted({c for s in r.tools.values() for c in s.per_category})
    lines += ["| category | " + " | ".join(tools) + " |",
              "|---|" + "---|" * len(tools)]
    for c in cats:
        cells = []
        for t in tools:
            pc = r.tools[t].per_category.get(c)
            cells.append(f"{pc['pass_rate']:.3f}" if pc else "—")
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
