"""Independent code-review orchestration and finding reconciliation."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .core import Task, classify, default_portfolio, route


REVIEWER_PROMPT = (
    "You are reviewing code you did not write.\n"
    "Task: {task}\n\n"
    "Inspect the complete submitted code below. Report only concrete, actionable "
    "defects; do not report style preferences or speculative concerns.\n\n"
    "{code}\n\n"
    "Return ONLY a JSON array. Each item must have severity (high, medium, or low), "
    "file, line (1-based integer), claim, and test (a short Python test snippet "
    "when practical; otherwise an empty string). Use [] when no defect is found."
)


@dataclass
class Finding:
    tool: str
    severity: str
    file: str
    line: int
    claim: str
    test: str = ""


@dataclass
class Issue:
    severity: str
    file: str
    line: int
    claim: str
    reviewers: list[str] = field(default_factory=list)
    confirmed: bool = False
    tests: list[str] = field(default_factory=list)


@dataclass
class ReviewResult:
    author_tool: str
    reviewers: list[str]
    findings: list[Finding] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    total_cost_usd: float = 0.0
    wall_ms: float = 0.0


def _json_array(text: str) -> list[Any]:
    """Extract a JSON array from plain or fenced model output."""
    if not isinstance(text, str):
        return []
    candidate = text.strip()
    fence = chr(96) * 3
    fenced = re.search(fence + r"(?:json)?\s*(.*?)" + fence, candidate, re.I | re.S)
    if fenced:
        candidate = fenced.group(1).strip()
    start, end = candidate.find("["), candidate.rfind("]")
    if start < 0 or end < start:
        return []
    try:
        raw = json.loads(candidate[start:end + 1])
    except (ValueError, TypeError):
        return []
    return raw if isinstance(raw, list) else []


def parse_findings(text: str, tool: str) -> list[Finding]:
    """Parse and validate reviewer JSON; malformed entries are ignored."""
    out: list[Finding] = []
    for item in _json_array(text):
        if not isinstance(item, dict):
            continue
        severity = str(item.get("severity", "low")).lower().strip()
        if severity not in {"high", "medium", "low"}:
            severity = "low"
        file_name = str(item.get("file", "")).strip()
        claim = str(item.get("claim", "")).strip()
        try:
            line = int(item.get("line", 0) or 0)
        except (TypeError, ValueError, OverflowError):
            continue
        if line < 1 or not file_name or not claim:
            continue
        out.append(Finding(str(tool), severity, file_name, line, claim,
                           str(item.get("test", "") or "").strip()))
    return out


def reconcile(findings: list[Finding], min_support: int = 2,
              tol: int = 1) -> list[Issue]:
    """Keep same-file, nearby-line clusters supported by distinct reviewers."""
    if min_support < 1:
        raise ValueError("min_support must be at least 1")
    if tol < 0:
        raise ValueError("tol cannot be negative")
    clusters: list[list[Finding]] = []
    for finding in sorted(findings, key=lambda f: (f.file, f.line, f.tool)):
        match = None
        for cluster in clusters:
            if cluster[0].file != finding.file:
                continue
            center = round(sum(x.line for x in cluster) / len(cluster))
            if abs(center - finding.line) <= tol:
                match = cluster
                break
        if match is None:
            clusters.append([finding])
        else:
            match.append(finding)

    rank = {"low": 0, "medium": 1, "high": 2}
    issues: list[Issue] = []
    for cluster in clusters:
        reviewers = sorted({f.tool for f in cluster})
        if len(reviewers) < min_support:
            continue
        representative = max(cluster, key=lambda f: rank.get(f.severity, 0))
        line = round(sum(f.line for f in cluster) / len(cluster))
        tests = list(dict.fromkeys(f.test for f in cluster if f.test))
        issues.append(Issue(representative.severity, representative.file, line,
                            representative.claim, reviewers, False, tests))
    return sorted(issues, key=lambda i: (i.file, i.line, -rank[i.severity]))


def _source_text(text: str) -> str:
    """Use the first fenced code block when present, otherwise the full response."""
    fence = chr(96) * 3
    match = re.search(fence + r"(?:[a-zA-Z0-9_+-]+)?\s*(.*?)" + fence, text, re.S)
    return match.group(1) if match else text


def _execute_reviewer_test(source: str, test: str) -> bool:
    """Run an explicitly requested reviewer test in a bounded subprocess.

    This is not a sandbox. Use a disposable isolated environment for untrusted
    model output; the subprocess timeout only limits wall time.
    """
    if not test.strip():
        return False
    program = source.rstrip() + "\n\n" + test.strip() + "\n"
    if len(program) > 100_000:
        return False
    with tempfile.TemporaryDirectory(prefix="ctree-review-") as directory:
        env = {"PATH": str(Path(sys.executable).parent), "HOME": directory,
               "TMPDIR": directory, "PYTHONIOENCODING": "utf-8"}
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-c", program], cwd=directory, env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, timeout=5, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
    return result.returncode == 0


def run_review(runner, task: str | Task, *, portfolio=None, learned=None,
               reviewers: list[str] | None = None, weights: dict[str, float] | None = None,
               min_support: int = 2, run_tests: bool = False) -> ReviewResult:
    """Author a response, solicit independent reviews, and reconcile agreement.

    The runner implements run(tool, prompt, role=...). Reviewers receive the
    author's returned text; no repository or filesystem is implicitly accessed.
    """
    if min_support < 1:
        raise ValueError("min_support must be at least 1")
    task_obj = classify(task) if isinstance(task, str) else task
    if not isinstance(task_obj, Task):
        raise TypeError("task must be a string or Task")
    tools = portfolio or default_portfolio()
    selected_route = route(task_obj, tools, learned)
    author = selected_route.primary
    started = time.perf_counter()
    notes: list[str] = []
    author_result = runner.run(author, task_obj.text, role="author")
    total_cost = float(getattr(author_result, "cost_usd", 0.0) or 0.0)
    source = _source_text(str(getattr(author_result, "text", "")))

    if reviewers is None:
        reviewer_names = [name for name in tools if name != author]
    else:
        reviewer_names = list(dict.fromkeys(
            name for name in reviewers if name in tools and name != author
        ))
    weight_map = weights or {}
    reviewer_names.sort(key=lambda name: (-float(weight_map.get(name, 1.0)), name))
    if not reviewer_names:
        notes.append("No independent reviewers are configured.")
    if len(reviewer_names) < min_support:
        notes.append(
            f"Only {len(reviewer_names)} independent reviewer(s) are available; "
            f"min_support={min_support} may yield no reconciled issues."
        )

    findings: list[Finding] = []
    for name in reviewer_names:
        prompt = REVIEWER_PROMPT.format(task=task_obj.text, code=source)
        result = runner.run(name, prompt, role="reviewer")
        total_cost += float(getattr(result, "cost_usd", 0.0) or 0.0)
        findings.extend(parse_findings(str(getattr(result, "text", "")), name))

    issues = reconcile(findings, min_support=min_support)
    if run_tests:
        notes.append(
            "Reviewer test snippets were executed in time-limited Python subprocesses; "
            "this is not a security sandbox."
        )
        for issue in issues:
            matching = [f.test for f in findings
                        if f.file == issue.file and abs(f.line - issue.line) <= 1 and f.test]
            issue.confirmed = any(_execute_reviewer_test(source, snippet)
                                  for snippet in matching)
            if not matching:
                notes.append(f"No executable reviewer test was supplied for {issue.file}:{issue.line}.")
    wall_ms = (time.perf_counter() - started) * 1000.0
    return ReviewResult(author, reviewer_names, findings, issues, notes,
                        total_cost, wall_ms)
