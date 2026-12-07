"""Probe registry: builtins + plugin loading + per-ctx factories."""
from __future__ import annotations

import importlib.util
import random as _rng
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

@dataclass
class Probe:
    name: str
    prompt: str
    expected: str
    kind: str = "contains"   # exact | contains | edge

_REGISTRY: dict[str, Callable[..., Probe]] = {}
_FACTORIES: dict[str, Callable[..., Probe]] = {}

def register(name: str, *, per_ctx: bool = False) -> Callable:
    def deco(fn: Callable) -> Callable:
        (_FACTORIES if per_ctx else _REGISTRY)[name] = fn
        return fn
    return deco

def load_plugins(paths: Iterable[str]) -> None:
    for p in paths:
        p = Path(p)
        if not p.is_file():
            raise FileNotFoundError(p)
        spec = importlib.util.spec_from_file_location(f"ctree_plugin_{p.stem}", p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)

def make(name: str, *, ctx: int = 0, seed: int = 0) -> Probe:
    if name in _FACTORIES:
        return _FACTORIES[name](ctx=ctx, seed=seed)
    if name in _REGISTRY:
        return _REGISTRY[name](seed=seed)
    raise KeyError(f"unknown probe: {name}; known={list_probes()}")

def list_probes() -> list[str]:
    return sorted(set(_REGISTRY) | set(_FACTORIES))

def make_many(
    names: Iterable[str],
    *,
    contexts: Iterable[int] = (8192, 32768, 65536),
) -> list[Probe]:
    out: list[Probe] = []
    for n in names:
        if n in _FACTORIES:
            for c in contexts:
                out.append(_FACTORIES[n](ctx=c))
        elif n in _REGISTRY:
            out.append(_REGISTRY[n]())
        else:
            raise KeyError(f"unknown probe: {n}; known={list_probes()}")
    return out

# ------------------------------------------------------------------ #
# Builtins
# ------------------------------------------------------------------ #

_FILLER = (
    "The meeting notes were revised twice. "
    "A vendor shipment arrived on schedule. "
    "The committee discussed the budget. "
    "The team reviewed the deployment plan. "
)

@register("needle", per_ctx=True)
def _needle(ctx: int = 8192, seed: int = 0) -> Probe:
    r = _rng.Random(seed)
    code = f"{r.randint(100000, 999999)}"
    target_words = max(64, int(ctx / 1.3))
    filler = _FILLER.strip()
    parts, n = [], 0
    depth = r.randint(10, 90) / 100.0
    inserted = False
    while n < target_words:
        parts.append(filler); n += len(filler.split())
        if not inserted and n >= target_words * depth:
            parts.append(f"SECRET CODE: {code}"); inserted = True
    if not inserted:
        parts.append(f"SECRET CODE: {code}")
    parts.append("Question: What is the secret code? Answer with just the code.")
    return Probe("needle", " ".join(parts), code, "exact")

@register("multihop")
def _multihop(seed: int = 0) -> Probe:
    names = ["Alice", "Bob", "Carol", "Dave", "Eve"]
    _rng.Random(seed).shuffle(names)
    chain = names[:4]
    sents = [f"{chain[i]} is older than {chain[i+1]}." for i in range(3)]
    return Probe("multihop", " ".join(sents) + " Who is the oldest? Answer with just the name.",
                 chain[0], "contains")

@register("refactor")
def _refactor(seed: int = 0) -> Probe:
    body = (
        "def process(data):\n    out = []\n    for x in data:\n"
        "        out.append(process_one(x))\n    return out\n\n"
        "def process_one(x):\n    return x * 2\n"
    )
    return Probe("refactor", f"Rename process -> transform in this code:\n```python\n{body}```",
                 "transform", "contains")

@register("faithfulness")
def _faithfulness(seed: int = 0) -> Probe:
    docs = [
        "Doc A: The Q3 budget grew 8%. Headcount stayed flat.",
        "Doc B: The Q3 budget grew 12%. Headcount fell 3%.",
        "Doc C: The Q3 budget shrank 2%. Headcount fell 1%.",
    ]
    prompt = (
        "\n".join(docs) + "\n\nSummarize the three docs. Include the range of budget changes "
        "and note disagreement. Be faithful to the sources."
    )
    return Probe("faithfulness", prompt, "8%", "contains")
