"""STUB: replace with the real core.py.

Declares the names cli.py, runner.py, profile.py and sweep.py import, so the
package imports cleanly. The routing and bandwidth logic is NOT implemented.
"""
from __future__ import annotations

from dataclasses import dataclass, field

@dataclass
class ModelSpec:
    name: str = "oss-moe-30b"
    total_params_b: float = 30.0
    active_params_b: float = 3.0
    layers: int = 48
    kv_heads: int = 4
    head_dim: int = 128
    dtype_bytes: int = 2
    attn: str = "gqa"
    window: int = 4096
    mla_factor: float = 0.125

@dataclass
class EvalPoint:
    ctx: int
    kv_gb: float
    weights_gb_per_token: float
    kv_gb_per_token: float
    tok_s: float
    kv_in_vram: bool
    verdict: str

@dataclass
class Task:
    text: str = ""
    involves_code: bool = False
    involves_research: bool = False
    involves_images: bool = False
    involves_artifacts: bool = False
    length_class: str = ""
    urgency: str = ""
    budget: str = ""

@dataclass
class Route:
    primary: str
    assist: str | None = None
    fallbacks: list = field(default_factory=list)
    reason: str = ""
    confidence: float = 0.0
    breakdown: dict = field(default_factory=dict)

@dataclass
class Tool:
    name: str
    code: float = 0.0
    research: float = 0.0
    artifacts: float = 0.0
    image_gen: float = 0.0
    cost_in: float = 0.0
    cost_out: float = 0.0
    latency_ms: float = 0.0
    max_ctx: int = 0

_NI = "stub: replace ctree/core.py with the real implementation"

def classify(text: str, **kw) -> Task: raise NotImplementedError(_NI)
def route(task, portfolio=None, learned=None) -> Route: raise NotImplementedError(_NI)
def kv_bytes(spec, ctx: int) -> int: raise NotImplementedError(_NI)
def bandwidth_model(spec, ctx: int, **hw) -> EvalPoint: raise NotImplementedError(_NI)
def compare_specs(base, contexts, **hw) -> dict: raise NotImplementedError(_NI)
def default_portfolio() -> dict[str, Tool]:
    return {n: Tool(n) for n in ("claude-code", "codex", "oss-moe")}
def load_config(path): raise NotImplementedError(_NI)
def portfolio_from_config(cfg): raise NotImplementedError(_NI)
def spec_from_config(cfg, name): raise NotImplementedError(_NI)
