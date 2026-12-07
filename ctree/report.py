"""Compose markdown report from eval/bench/sweep/learn results."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

def _table(rows: list[dict], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |"
    sep  = "| " + " | ".join("---" for _ in cols) + " |"
    body = "\n".join(
        "| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows
    )
    return "\n".join([head, sep, body])

def build(
    *,
    spec: dict,
    eval_points: list[dict],
    bench_summary: dict | None = None,
    sweep_rows: list[dict] | None = None,
    learned: dict | None = None,
    title: str = "ctree report",
) -> str:
    parts = [f"# {title}", "", f"_generated {datetime.now(timezone.utc).isoformat()}_", ""]

    parts += ["## Model", "```json", str(spec), "```", ""]

    parts += ["## Bandwidth / KV at long context",
              _table(eval_points,
                     ["ctx", "kv_gb", "weights_gb_per_token", "kv_gb_per_token",
                      "tok_s", "kv_in_vram", "verdict"]), ""]

    if bench_summary:
        parts += ["## Bench", _table(bench_summary["rows"],
                                     ["probe", "ctx", "runs", "pass_rate",
                                      "lat_p50", "lat_p95", "tok_s_p50"]), ""]

    if sweep_rows:
        passing = [r for r in sweep_rows if r["ok"]]
        parts += [f"## Sweep — {len(passing)}/{len(sweep_rows)} configs pass",
                  _table(passing,
                         ["spec", "ctx", "bw_ram_gbs", "bw_vram_gbs", "vram_gb",
                          "kv_gb", "tok_s"]), ""]

    if learned:
        rows = [{"tool": t, **m} for t, m in learned.get("multipliers", {}).items()]
        cols = ["tool"] + sorted({k for r in rows for k in r if k != "tool"})
        parts += [f"## Learned multipliers (n={learned.get('n_outcomes', 0)})",
                  _table(rows, cols), ""]

    return "\n".join(parts)

def write(path: str | Path, md: str) -> None:
    Path(path).write_text(md)
