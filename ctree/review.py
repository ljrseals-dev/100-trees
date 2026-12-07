"""STUB: replace with the real review.py.

reviewbench.py and cli.py import from this module. Interfaces below are
inferred from how they are used; they are not the original implementation.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

REVIEWER_PROMPT = (
    "You are reviewing code you did not write.\n"
    "Task: {task}\n\n{code}\n\n"
    "Return ONLY a JSON array of findings: "
    '[{{"severity": "high|medium|low", "file": "...", "line": 0, '
    '"claim": "...", "test": "..."}}]'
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
    reviewers: list = field(default_factory=list)
    confirmed: bool = False

def parse_findings(text: str, tool: str) -> list[Finding]:
    try:
        raw = json.loads(text[text.index("["): text.rindex("]") + 1])
    except (ValueError, json.JSONDecodeError):
        return []
    out = []
    for r in raw:
        if isinstance(r, dict):
            out.append(Finding(tool, str(r.get("severity", "low")), str(r.get("file", "")),
                               int(r.get("line", 0) or 0), str(r.get("claim", "")),
                               str(r.get("test", ""))))
    return out

def reconcile(findings: list[Finding], min_support: int = 2, tol: int = 1) -> list[Issue]:
    """Cluster by nearby line; keep clusters seen by >= min_support distinct tools."""
    clusters: list[list[Finding]] = []
    for f in sorted(findings, key=lambda x: x.line):
        for c in clusters:
            if abs(c[0].line - f.line) <= tol:
                c.append(f); break
        else:
            clusters.append([f])
    out = []
    for c in clusters:
        tools = sorted({f.tool for f in c})
        if len(tools) >= min_support:
            out.append(Issue(c[0].severity, c[0].file, c[0].line, c[0].claim, tools))
    return out

def run_review(*args, **kwargs):
    raise NotImplementedError("stub: replace ctree/review.py with the real implementation")
