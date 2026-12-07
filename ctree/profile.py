"""Fit bw_ram_gbs / bw_vram_gbs from an observed trace (2D grid + coord descent)."""
from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

from .core import ModelSpec, bandwidth_model

def _mse_log(trace: list[dict], spec: ModelSpec, *, bw_ram: float, bw_vram: float,
             vram_gb: float, overlap: bool) -> float:
    s = 0.0
    for row in trace:
        ctx = int(row["ctx"])
        obs = float(row["tok_s"])
        if obs <= 0:
            continue
        pred = bandwidth_model(
            spec, ctx,
            bw_ram_gbs=bw_ram, bw_vram_gbs=bw_vram,
            vram_gb=vram_gb, overlap=overlap,
        ).tok_s
        if pred <= 0:
            return float("inf")
        s += (math.log(pred) - math.log(obs)) ** 2
    return s / max(1, len(trace))

def fit(
    trace: list[dict],
    spec: ModelSpec,
    *,
    vram_gb: float = 24.0,
    overlap: bool = False,
    ram_grid: list[float] | None = None,
    vram_grid: list[float] | None = None,
    rounds: int = 3,
) -> dict[str, Any]:
    if not trace:
        raise ValueError("empty trace")

    ram_grid = ram_grid or [20, 40, 60, 80, 120, 160, 240, 320, 480, 640]
    vram_grid = vram_grid or [200, 400, 600, 800, 1000, 1500, 2000, 3000, 4000, 6000]

    best_ram = min(ram_grid, key=lambda r: _mse_log(trace, spec, bw_ram=r,
                                                    bw_vram=1000, vram_gb=vram_gb, overlap=overlap))
    best_vram = min(vram_grid, key=lambda v: _mse_log(trace, spec, bw_ram=best_ram,
                                                      bw_vram=v, vram_gb=vram_gb, overlap=overlap))
    best_mse = _mse_log(trace, spec, bw_ram=best_ram, bw_vram=best_vram,
                        vram_gb=vram_gb, overlap=overlap)

    def _refine(grid: list[float], around: float, factor: float = 0.5, n: int = 9) -> list[float]:
        lo, hi = around * (1 - factor), around * (1 + factor)
        return [lo + (hi - lo) * i / (n - 1) for i in range(n)]

    for _ in range(rounds):
        best_ram = min(_refine(ram_grid, best_ram),
                       key=lambda r: _mse_log(trace, spec, bw_ram=r, bw_vram=best_vram,
                                              vram_gb=vram_gb, overlap=overlap))
        best_vram = min(_refine(vram_grid, best_vram),
                        key=lambda v: _mse_log(trace, spec, bw_ram=best_ram, bw_vram=v,
                                               vram_gb=vram_gb, overlap=overlap))
        mse = _mse_log(trace, spec, bw_ram=best_ram, bw_vram=best_vram,
                       vram_gb=vram_gb, overlap=overlap)
        if mse >= best_mse:
            break
        best_mse = mse

    residuals = []
    for row in trace:
        ctx = int(row["ctx"])
        pred = bandwidth_model(spec, ctx, bw_ram_gbs=best_ram, bw_vram_gbs=best_vram,
                               vram_gb=vram_gb, overlap=overlap).tok_s
        residuals.append({
            "ctx": ctx,
            "observed": float(row["tok_s"]),
            "predicted": pred,
            "log_err": math.log(pred / float(row["tok_s"])) if float(row["tok_s"]) > 0 else None,
        })

    return {
        "spec": asdict(spec),
        "fit": {
            "bw_ram_gbs": round(best_ram, 1),
            "bw_vram_gbs": round(best_vram, 1),
            "vram_gb": vram_gb,
            "overlap": overlap,
            "log_mse": round(best_mse, 5),
            "n_points": len(trace),
        },
        "residuals": residuals,
    }
