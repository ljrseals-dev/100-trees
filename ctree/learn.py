"""Outcome log -> per-(tool, feature) Beta-smoothed multipliers."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FEATURES = (
    "involves_code", "involves_research", "involves_images",
    "involves_artifacts", "length_long", "urgency_batch", "budget_tight",
)

@dataclass
class Outcome:
    tool: str
    success: bool
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    features: dict[str, bool] = field(default_factory=dict)
    ts: str = ""

def features_of(task: Any) -> dict[str, bool]:
    return {
        "involves_code": bool(getattr(task, "involves_code", False)),
        "involves_research": bool(getattr(task, "involves_research", False)),
        "involves_images": bool(getattr(task, "involves_images", False)),
        "involves_artifacts": bool(getattr(task, "involves_artifacts", False)),
        "length_long": getattr(task, "length_class", "") == "long",
        "urgency_batch": getattr(task, "urgency", "") == "batch",
        "budget_tight": getattr(task, "budget", "") == "tight",
    }

def log_outcome(path: str | Path, outcome: Outcome) -> None:
    if not outcome.ts:
        outcome.ts = datetime.now(timezone.utc).isoformat()
    with Path(path).open("a") as f:
        f.write(json.dumps(asdict(outcome), default=str) + "\n")

def fit(
    log_path: str | Path,
    *,
    prior_strength: float = 2.0,
    shrink: float = 0.5,
    min_count: int = 3,
) -> dict:
    """
    Beta-Binomial mean per (tool, feature), shrunk toward 0.5 by `shrink`
    (0 = raw mean, 1 = constant 0.5). Features with < min_count observations
    collapse to 0.5 (neutral).
    """
    counts: dict[str, dict[str, list[int]]] = {}
    n = 0
    for line in Path(log_path).read_text().splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        n += 1
        tool = o["tool"]
        succ = 1 if o["success"] else 0
        for feat, on in o.get("features", {}).items():
            if not on:
                continue
            bucket = counts.setdefault(tool, {}).setdefault(feat, [0, 0])
            bucket[0] += succ
            bucket[1] += 1 - succ

    multipliers: dict[str, dict[str, float]] = {}
    for tool, per_feat in counts.items():
        multipliers[tool] = {}
        for feat, (s, f) in per_feat.items():
            if s + f < min_count:
                multipliers[tool][feat] = 0.5
                continue
            a = prior_strength + s
            b = prior_strength + f
            mean = a / (a + b)
            shrunk = 0.5 * shrink + mean * (1.0 - shrink)
            multipliers[tool][feat] = round(shrunk, 4)

    return {
        "version": 1,
        "fitted_at": datetime.now(timezone.utc).isoformat(),
        "n_outcomes": n,
        "prior_strength": prior_strength,
        "shrink": shrink,
        "multipliers": multipliers,
    }

def save(model: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(model, indent=2))

def load(path: str | Path) -> dict | None:
    p = Path(path)
    if not p.is_file():
        return None
    return json.loads(p.read_text())
