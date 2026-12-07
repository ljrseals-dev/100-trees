"""Save / diff eval snapshots as regression guard."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

def save(payload: dict, path: str | Path) -> None:
    payload = {**payload, "_saved_at": datetime.now(timezone.utc).isoformat()}
    Path(path).write_text(json.dumps(payload, indent=2))

def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())

def diff(prev: dict, cur: dict, *, tok_s_tol: float = 0.05) -> list[dict]:
    """Compare eval payloads (list of EvalPoint dicts under 'points')."""
    prev_pts = {p["ctx"]: p for p in prev.get("points", [])}
    cur_pts  = {p["ctx"]: p for p in cur.get("points", [])}
    out = []
    for ctx in sorted(set(prev_pts) | set(cur_pts)):
        a, b = prev_pts.get(ctx), cur_pts.get(ctx)
        if a is None:
            out.append({"ctx": ctx, "status": "new"}); continue
        if b is None:
            out.append({"ctx": ctx, "status": "removed"}); continue
        rel = (b["tok_s"] - a["tok_s"]) / a["tok_s"] if a["tok_s"] else 0.0
        if abs(rel) <= tok_s_tol:
            status = "ok"
        elif rel < 0:
            status = "regression"
        else:
            status = "improvement"
        out.append({
            "ctx": ctx,
            "status": status,
            "tok_s_prev": a["tok_s"],
            "tok_s_cur": b["tok_s"],
            "rel_delta": round(rel, 4),
            "verdict_prev": a["verdict"],
            "verdict_cur": b["verdict"],
        })
    return out
