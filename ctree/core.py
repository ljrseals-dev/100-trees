"""Task classification, tool routing, and transformer KV/bandwidth estimates."""
from __future__ import annotations

import re
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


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
    length_class: str = "medium"
    urgency: str = "normal"
    budget: str = "normal"


@dataclass
class Route:
    primary: str
    assist: str | None = None
    fallbacks: list[str] = field(default_factory=list)
    reason: str = ""
    confidence: float = 0.0
    breakdown: dict[str, dict[str, float]] = field(default_factory=dict)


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


_WORDS = {
    "code": re.compile(
        r"\b(code|coding|program|programming|python|javascript|typescript|"
        r"rust|c\+\+|bash|shell|repo|repository|refactor|debug|bug|"
        r"function|class|api|test|tests|compile|build|implement|fix|"
        r"software|script|module|commit|pull request)\b", re.I),
    "research": re.compile(
        r"\b(research|investigate|compare|evaluate|sources|citations|"
        r"literature|survey|benchmark|analyze|analysis|findings)\b", re.I),
    "images": re.compile(
        r"\b(image|images|picture|photo|sprite|sprites|icon|icons|"
        r"mockup|mockups|illustration|illustrations|logo|banner|"
        r"texture|artwork|visual|visuals|draw|render|generate art)\b", re.I),
    "artifacts": re.compile(
        r"\b(document|documents|report|proposal|spreadsheet|workbook|"
        r"presentation|slides|pdf|release|package|artifact|artifacts|"
        r"write[- ]up|readme)\b", re.I),
}


def classify(text: str, **kw: Any) -> Task:
    """Classify a request using keyword signals and caller overrides."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    lower = text.lower()
    words = len(text.split())
    task = Task(
        text=text,
        involves_code=bool(_WORDS["code"].search(text)),
        involves_research=bool(_WORDS["research"].search(text)),
        involves_images=bool(_WORDS["images"].search(text)),
        involves_artifacts=bool(_WORDS["artifacts"].search(text)),
        length_class="short" if words < 40 else "long" if words > 250 else "medium",
        urgency="urgent" if re.search(r"\b(urgent|asap|immediately|deadline)\b", lower) else "normal",
        budget="tight" if re.search(r"\b(cheap|cheapest|low[- ]cost|tight budget|budget)\b", lower) else "normal",
    )
    aliases = {"code": "involves_code", "research": "involves_research",
               "images": "involves_images", "artifacts": "involves_artifacts"}
    for key, value in kw.items():
        target = aliases.get(key, key)
        if not hasattr(task, target):
            raise TypeError(f"unexpected classification option: {key}")
        setattr(task, target, value)
    return task


def default_portfolio() -> dict[str, Tool]:
    """Return editable example capability priors, not vendor performance claims."""
    return {
        "claude-code": Tool("claude-code", code=1.00, research=0.72,
                            artifacts=0.78, image_gen=0.05,
                            cost_in=3.0, cost_out=15.0, latency_ms=900, max_ctx=200000),
        "codex": Tool("codex", code=0.55, research=0.72,
                      artifacts=0.92, image_gen=0.90,
                      cost_in=2.0, cost_out=8.0, latency_ms=850, max_ctx=200000),
        "oss-moe": Tool("oss-moe", code=0.58, research=0.42,
                        artifacts=0.48, image_gen=0.05,
                        cost_in=0.10, cost_out=0.20, latency_ms=500, max_ctx=32768),
    }


def _tool_from_mapping(name: str, values: dict[str, Any]) -> Tool:
    allowed = set(Tool.__dataclass_fields__) - {"name"}
    return Tool(name=name, **{k: v for k, v in values.items() if k in allowed})


def portfolio_from_config(cfg: dict[str, Any]) -> dict[str, Tool]:
    """Load tool definitions from TOML [tools.<name>] or [portfolio.<name>]."""
    section = cfg.get("tools", cfg.get("portfolio", {}))
    if not isinstance(section, dict) or not section:
        return default_portfolio()
    result = {name: _tool_from_mapping(name, values)
              for name, values in section.items() if isinstance(values, dict)}
    if not result:
        raise ValueError("config contains no valid tool definitions")
    return result


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a TOML configuration file."""
    with Path(path).open("rb") as stream:
        data = tomllib.load(stream)
    if not isinstance(data, dict):
        raise ValueError("configuration root must be a TOML table")
    return data


def spec_from_config(cfg: dict[str, Any], name: str) -> ModelSpec:
    """Build a model specification from [models.<name>], with safe defaults."""
    models = cfg.get("models", {})
    values = models.get(name, {}) if isinstance(models, dict) else {}
    if not isinstance(values, dict):
        raise ValueError(f"model config {name!r} must be a TOML table")
    allowed = set(ModelSpec.__dataclass_fields__) - {"name"}
    return _validated_spec(ModelSpec(name=name, **{
        k: v for k, v in values.items() if k in allowed
    }))


def _validated_spec(spec: ModelSpec) -> ModelSpec:
    for name in ("total_params_b", "active_params_b", "layers", "kv_heads",
                 "head_dim", "dtype_bytes", "window", "mla_factor"):
        if getattr(spec, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if spec.active_params_b > spec.total_params_b:
        raise ValueError("active_params_b cannot exceed total_params_b")
    if spec.attn not in {"mha", "gqa", "mqa", "mla", "sliding"}:
        raise ValueError(f"unsupported attention type: {spec.attn}")
    return spec


def route(task: Task | str, portfolio: dict[str, Tool] | None = None,
          learned: dict[str, Any] | None = None) -> Route:
    """Choose a primary tool using capability priors and optional learned factors."""
    if isinstance(task, str):
        task = classify(task)
    if not isinstance(task, Task):
        raise TypeError("task must be a Task or string")
    tools = portfolio or default_portfolio()
    if not tools:
        raise ValueError("portfolio must contain at least one tool")

    scores, breakdown = _score_tools(task, tools, learned)
    ordered = sorted(scores, key=lambda n: (scores[n], n), reverse=True)
    if task.involves_images and task.involves_code:
        primary = "codex" if "codex" in tools else max(tools, key=lambda n: tools[n].image_gen)
        assist = "claude-code" if "claude-code" in tools and primary != "claude-code" else None
        if assist is None:
            assist = max((n for n in tools if n != primary),
                         key=lambda n: tools[n].code, default=None)
        return Route(primary, assist, [n for n in ordered if n not in {primary, assist}],
                     "mixed image and code work is split into asset and implementation roles",
                     1.0, breakdown)

    primary = ordered[0]
    confidence = 1.0 if len(ordered) == 1 else max(
        0.0, min(1.0, (scores[primary] - scores[ordered[1]]) /
                 max(abs(scores[primary]), 1e-9)))
    if task.involves_images:
        reason = "image and visual-asset capability has the strongest task signal"
    elif task.involves_code:
        reason = "software engineering capability has the strongest task signal"
    elif task.involves_research:
        reason = "research capability has the strongest task signal"
    elif task.involves_artifacts:
        reason = "artifact production capability has the strongest task signal"
    elif task.budget == "tight":
        reason = "general task routed to the lowest-cost available option"
    else:
        reason = "general task routed by the configured capability portfolio"
    return Route(primary, None, ordered[1:], reason, confidence, breakdown)


def _score_tools(task: Task, tools: dict[str, Tool],
                 learned: dict[str, Any] | None) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    active = {"code": task.involves_code, "research": task.involves_research,
              "artifacts": task.involves_artifacts, "image_gen": task.involves_images}
    if not any(active.values()):
        active["general"] = True
    multipliers = (learned or {}).get("multipliers", learned or {})
    scores: dict[str, float] = {}
    breakdown: dict[str, dict[str, float]] = {}
    for name, tool in tools.items():
        row: dict[str, float] = {}
        for dim, enabled in active.items():
            if not enabled:
                continue
            base = getattr(tool, dim, 0.0) if dim != "general" else (
                0.55 * tool.code + 0.25 * tool.research + 0.20 * tool.artifacts)
            factor = multipliers.get(name, {}).get(
                "involves_" + dim if dim != "general" else "general", 1.0)
            if not isinstance(factor, (int, float)) or factor < 0:
                factor = 1.0
            row[dim] = float(base) * float(factor)
        if task.budget == "tight":
            row["budget"] = 1.0 / (1.0 + max(0.0, tool.cost_in + tool.cost_out))
        scores[name] = sum(row.values())
        breakdown[name] = row
    return scores, breakdown


def _kv_heads(spec: ModelSpec) -> int:
    return 1 if spec.attn == "mqa" else spec.kv_heads


def kv_bytes(spec: ModelSpec, ctx: int) -> int:
    """Return approximate resident KV-cache bytes for one sequence."""
    _validated_spec(spec)
    if not isinstance(ctx, int) or isinstance(ctx, bool) or ctx <= 0:
        raise ValueError("ctx must be a positive integer")
    effective_ctx = min(ctx, spec.window) if spec.attn == "sliding" else ctx
    size = 2 * spec.layers * effective_ctx * _kv_heads(spec) * spec.head_dim * spec.dtype_bytes
    if spec.attn == "mla":
        size = int(size * spec.mla_factor)
    return int(size)


def bandwidth_model(spec: ModelSpec, ctx: int, *, bw_ram_gbs: float = 80.0,
                    bw_vram_gbs: float = 900.0, vram_gb: float = 24.0,
                    overlap: bool = False) -> EvalPoint:
    """Estimate decode throughput; GB is decimal and host-spilled KV uses RAM BW."""
    _validated_spec(spec)
    if ctx <= 0:
        raise ValueError("ctx must be positive")
    for name, value in (("bw_ram_gbs", bw_ram_gbs),
                        ("bw_vram_gbs", bw_vram_gbs), ("vram_gb", vram_gb)):
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    kv_gb = kv_bytes(spec, int(ctx)) / 1_000_000_000
    weights = spec.active_params_b * spec.dtype_bytes
    kv_in_vram = kv_gb <= vram_gb
    kv_bw = bw_vram_gbs if kv_in_vram else bw_ram_gbs
    weights_fit_in_vram = spec.total_params_b * spec.dtype_bytes <= vram_gb\n    weight_bw = bw_vram_gbs if weights_fit_in_vram else bw_ram_gbs\n    weight_time = weights / weight_bw
    kv_time = kv_gb / kv_bw
    seconds_per_token = max(weight_time, kv_time) if overlap else weight_time + kv_time
    tok_s = 1.0 / seconds_per_token
    if kv_in_vram:
        verdict = "comfortable" if kv_gb <= vram_gb * 0.5 else "fits"
    elif kv_gb > vram_gb * 2:
        verdict = "cliff (KV >> VRAM)"
    else:
        verdict = "spills (KV -> RAM)"
    return EvalPoint(int(ctx), kv_gb, weights, kv_gb, tok_s, kv_in_vram, verdict)


def compare_specs(base: ModelSpec, contexts: list[int], **hw: Any) -> dict[str, list[EvalPoint]]:
    """Compare GQA, MQA, MLA, and sliding-window variants."""
    variants = {
        "gqa": ModelSpec(**{**asdict(base), "attn": "gqa"}),
        "mqa": ModelSpec(**{**asdict(base), "attn": "mqa"}),
        "mla": ModelSpec(**{**asdict(base), "attn": "mla"}),
        "sliding": ModelSpec(**{**asdict(base), "attn": "sliding"}),
    }
    return {name: [bandwidth_model(spec, ctx, **hw) for ctx in contexts]
            for name, spec in variants.items()}
