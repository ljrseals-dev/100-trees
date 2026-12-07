"""Seeded-bug eval: does multi-model review beat a single reviewer, and at what cost?

Each reviewer sees each snippet once per run. Every condition (single tool,
any-of-N, majority, unanimous) is then scored offline from the same cached
findings, so comparisons are paired and cost one pass.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from itertools import combinations

from .bench import Completion
from .core import default_portfolio
from .review import REVIEWER_PROMPT, Finding, parse_findings, reconcile
from .stats import mcnemar_exact

TASK = "Review this snippet for defects."


@dataclass(frozen=True)
class Case:
    case_id: str
    code: str
    truth: tuple[tuple[str, int], ...] = ()   # (file, line); empty = clean snippet


def _c(case_id: str, body: str, line: int | None = None) -> Case:
    code = f"# CASE: {case_id}\n{body}"
    return Case(case_id, code, (("case.py", line),) if line else ())


# Line 1 is the CASE comment, so body line k is code line k + 1.
CASES: list[Case] = [
    _c("off_by_one",
       "def last_n(xs, n):\n    return xs[len(xs) - n - 1:]\n", 3),
    _c("mutable_default",
       "def add_item(item, bucket=[]):\n    bucket.append(item)\n    return bucket\n", 2),
    _c("avg_div",
       "def average(xs):\n    if not xs:\n        return 0\n"
       "    return sum(xs) / (len(xs) + 1)\n", 5),
    _c("sql_inject",
       "def find_user(db, name):\n"
       "    q = \"SELECT * FROM users WHERE name = '\" + name + \"'\"\n"
       "    return db.execute(q)\n", 3),
    _c("bare_except",
       "def parse_int(s):\n    try:\n        return int(s)\n    except:\n        return 0\n", 5),
    _c("range_end",
       "def parse_range(s):\n    a, b = s.split('-')\n"
       "    return list(range(int(a), int(b)))\n", 4),
    _c("dedupe_order",
       "def dedupe(xs):\n    return list(set(xs))\n", 3),          # loses first-seen order
    _c("unclosed_file",
       "def read_all(path):\n    f = open(path)\n    return f.read()\n", 3),
    _c("path_traversal",
       "def read_upload(base, name):\n    return open(base + \"/\" + name).read()\n", 3),
    _c("sort_returns_none",
       "def top3(xs):\n    return xs.sort(reverse=True)[:3]\n", 3),
    _c("is_literal",
       "def is_admin(role):\n    return role is \"admin\"\n", 3),
    _c("hardcoded_secret",
       "API_KEY = \"sk-live-1234567890abcdef\"\n"
       "def headers():\n    return {\"Authorization\": \"Bearer \" + API_KEY}\n", 2),
    _c("remove_while_iterating",
       "def drop_negatives(xs):\n    for x in xs:\n        if x < 0:\n"
       "            xs.remove(x)\n    return xs\n", 5),
    _c("clean_join", "def join_words(ws):\n    return \" \".join(ws)\n"),
    _c("clean_read",
       "def read_all(path):\n    with open(path) as f:\n        return f.read()\n"),
    _c("clean_sum", "def total(xs):\n    return sum(xs)\n"),
    _c("clean_even",
       "def evens(xs):\n    return [x for x in xs if x % 2 == 0]\n"),
]


# ------------------------------------------------------------------ #
# Collect reviewer output once
# ------------------------------------------------------------------ #

def collect(clients: dict, cases: list[Case] = None, *, runs: int = 1,
            portfolio=None) -> dict[tuple[str, str, int], tuple[list[Finding], float]]:
    cases = cases or CASES
    p = portfolio or default_portfolio()
    data = {}
    for c in cases:
        prompt = REVIEWER_PROMPT.format(task=TASK, code=c.code)
        for tool, client in clients.items():
            for run in range(runs):
                comp = client.complete(prompt, max_tokens=512)
                t = p.get(tool)
                cost = ((comp.prompt_tokens * t.cost_in
                         + comp.completion_tokens * t.cost_out) / 1e6) if t else 0.0
                data[(c.case_id, tool, run)] = (parse_findings(comp.text, tool), cost)
    return data


# ------------------------------------------------------------------ #
# Score every condition from the cache
# ------------------------------------------------------------------ #

@dataclass
class Score:
    label: str
    tools: tuple[str, ...]
    min_support: int
    recall: float
    precision: float
    f1: float
    fp_per_clean: float
    cost_usd: float
    cost_per_catch: float
    detected: dict = field(default_factory=dict)   # (case_id, run) -> bool


def conditions(tools: list[str]) -> list[tuple[tuple[str, ...], int]]:
    out = []
    for k in range(1, len(tools) + 1):
        for subset in combinations(sorted(tools), k):
            for m in range(1, k + 1):
                out.append((subset, m))
    return out


def _hit(issue, truth, tol: int) -> bool:
    return issue.line > 0 and any(abs(issue.line - ln) <= tol for _, ln in truth)


def evaluate(data, cases: list[Case], tools: list[str], runs: int,
             tol: int = 1) -> list[Score]:
    scores = []
    for subset, m in conditions(tools):
        det, tp, fp, fp_clean = {}, 0, 0, 0
        bug_trials = clean_trials = caught = 0
        cost = 0.0
        for c in cases:
            for run in range(runs):
                fs: list[Finding] = []
                for t in subset:
                    f, cst = data[(c.case_id, t, run)]
                    fs += f
                    cost += cst
                issues = reconcile(fs, min_support=m)
                good = [i for i in issues if _hit(i, c.truth, tol)]
                tp += len(good)
                fp += len(issues) - len(good)
                if c.truth:
                    bug_trials += 1
                    det[(c.case_id, run)] = bool(good)
                    caught += bool(good)
                else:
                    clean_trials += 1
                    fp_clean += len(issues)
        recall = caught / bug_trials if bug_trials else 0.0
        precision = tp / (tp + fp) if tp + fp else 1.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        scores.append(Score(
            label=f"{'+'.join(subset)}@{m}", tools=subset, min_support=m,
            recall=recall, precision=precision, f1=f1,
            fp_per_clean=fp_clean / clean_trials if clean_trials else 0.0,
            cost_usd=cost, cost_per_catch=(cost / caught) if caught else float("inf"),
            detected=det,
        ))
    return scores


def compare(a: Score, b: Score) -> dict:
    """Paired exact McNemar on per-trial bug detection."""
    keys = sorted(set(a.detected) & set(b.detected))
    a_only = sum(1 for k in keys if a.detected[k] and not b.detected[k])
    b_only = sum(1 for k in keys if b.detected[k] and not a.detected[k])
    return {"a": a.label, "b": b.label, "n": len(keys),
            "a_only": a_only, "b_only": b_only, "p": mcnemar_exact(a_only, b_only)}


def to_markdown(scores: list[Score], runs: int, tol: int = 1) -> str:
    rows = sorted(scores, key=lambda s: (-s.f1, s.cost_usd))
    lines = [f"# review-bench ({runs} run(s) per case, line tol ±{tol})", "",
             "| condition | recall | precision | F1 | FP/clean | $ | $/catch |",
             "|---|---|---|---|---|---|---|"]
    for s in rows:
        cpc = f"{s.cost_per_catch:.5f}" if s.cost_per_catch != float("inf") else "—"
        lines.append(f"| {s.label} | {s.recall:.3f} | {s.precision:.3f} | {s.f1:.3f} | "
                     f"{s.fp_per_clean:.3f} | {s.cost_usd:.5f} | {cpc} |")
    singles = [s for s in scores if len(s.tools) == 1]
    if singles and rows:
        best, best_single = rows[0], max(singles, key=lambda s: s.f1)
        if len(best.tools) > 1 and best is not best_single:
            c = compare(best, best_single)
            lines += ["", "## Best condition vs best single reviewer", "",
                      f"{c['a']} vs {c['b']}: caught-only {c['a_only']} / {c['b_only']} "
                      f"over {c['n']} paired trials, McNemar p={c['p']:.4f}"]
    lines += ["", "_Snippets are tiny and hand-seeded: read this as a harness check and a "
              "relative signal, not a benchmark. At temperature 0, runs>1 just repeats._", ""]
    return "\n".join(lines)


def to_json(scores: list[Score]) -> str:
    return json.dumps([{k: v for k, v in s.__dict__.items() if k != "detected"}
                       for s in scores], indent=2, default=str)


# ------------------------------------------------------------------ #
# Mock reviewer with known skill, to self-test the harness
# ------------------------------------------------------------------ #

class SeededMockReviewer:
    """Finds the seeded bug with prob `tp`; emits a spurious finding with prob `fp`.
    Spurious findings use unique claims and far-apart lines per `slot`, so they
    never coincide across reviewers: agreement filtering should remove them."""

    def __init__(self, tp: float = 0.8, fp: float = 0.3, seed: int = 0, slot: int = 0,
                 cases: list | None = None):
        self.tp, self.fp, self.slot = tp, fp, slot
        self.cases = cases if cases is not None else CASES
        self.rng = random.Random(seed)

    def _word(self) -> str:
        return "".join(self.rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6))

    def complete(self, prompt: str, max_tokens: int = 512) -> Completion:
        m = re.search(r"# CASE:\s*(\w+)", prompt)
        case = next((c for c in self.cases if m and c.case_id == m.group(1)), None)
        items = []
        if case and case.truth and self.rng.random() < self.tp:
            items.append({"severity": "high", "file": "case.py", "line": case.truth[0][1],
                          "claim": f"seeded defect in {case.case_id} fails on input",
                          "test": ""})
        if self.rng.random() < self.fp:
            items.append({"severity": "low", "file": "case.py",
                          "line": 1000 * (self.slot + 1) + 50 + self.rng.randint(0, 5),
                          "claim": f"nit {self._word()} {self._word()} {self._word()}",
                          "test": ""})
        text = json.dumps(items)
        return Completion(text=text, prompt_tokens=int(len(prompt.split()) * 1.3),
                          completion_tokens=max(1, len(text.split())), latency_ms=10.0)
