"""Grid over spec variants x hardware -> surviving configs per ctx."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from itertools import product

from .core import ModelSpec, bandwidth_model

def default_specs(base: ModelSpec) -> list[ModelSpec]:
    variants = []
    for attn, extra in (
        ("gqa", {}),
        ("mqa", {}),
        ("mla", {"mla_factor": 0.125}),
        ("sliding", {"window": 4096}),
        ("sliding", {"window": 8192}),
    ):
        variants.append(ModelSpec(**{**asdict(base), "attn": attn, **extra,
                                     "name": f"{base.name}-{attn}"
                                             + (f"-w{extra['window']}" if 'window' in extra else "")}))
    return variants

def sweep(
    specs: list[ModelSpec],
    contexts: list[int],
    hw_grid: list[dict],
    *,
    min_tok_s: float = 5.0,
    require_fits: bool = True,
) -> list[dict]:
    """Return flat rows; `ok` = passes min_tok_s and (if required) KV fits VRAM."""
    rows = []
    for spec, hw, ctx in product(specs, hw_grid, contexts):
        p = bandwidth_model(spec, ctx,
                            bw_ram_gbs=hw["bw_ram_gbs"],
                            bw_vram_gbs=hw["bw_vram_gbs"],
                            vram_gb=hw["vram_gb"],
                            overlap=hw.get("overlap", False))
        ok = p.tok_s >= min_tok_s and (p.kv_in_vram or not require_fits)
        rows.append({
            "spec": spec.name,
            "attn": spec.attn,
            "window": spec.window,
            "mla_factor": spec.mla_factor,
            "ctx": ctx,
            "bw_ram_gbs": hw["bw_ram_gbs"],
            "bw_vram_gbs": hw["bw_vram_gbs"],
            "vram_gb": hw["vram_gb"],
            "overlap": hw.get("overlap", False),
            "kv_gb": p.kv_gb,
            "tok_s": p.tok_s,
            "kv_in_vram": p.kv_in_vram,
            "verdict": p.verdict,
            "ok": ok,
        })
    return rows

def survivors(rows: list[dict]) -> list[dict]:
    """Per (ctx, hw), the fastest spec that passes."""
    g: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        g[(r["ctx"], r["bw_ram_gbs"], r["bw_vram_gbs"], r["vram_gb"], r["overlap"])].append(r)
    out = []
    for key, rs in g.items():
        passing = [r for r in rs if r["ok"]]
        if not passing:
            out.append({"key": key, "winner": None, "best_tok_s": None, "n_passing": 0})
            continue
        win = max(passing, key=lambda r: r["tok_s"])
        out.append({"key": key, "winner": win["spec"], "best_tok_s": win["tok_s"],
                    "n_passing": len(passing)})
    return out
