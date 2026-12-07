"""Runners + split-route orchestration."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Protocol

from .core import Task, Route, route

@dataclass
class Result:
    tool: str
    text: str
    cost_usd: float
    latency_ms: float
    meta: dict = field(default_factory=dict)

class Runner(Protocol):
    def run(self, tool: str, prompt: str, *, role: str = "primary") -> Result: ...

class MockRunner:
    def __init__(self, delay_ms: float = 200.0):
        self.delay_ms = delay_ms

    def run(self, tool: str, prompt: str, *, role: str = "primary") -> Result:
        time.sleep(self.delay_ms / 1000.0)
        if tool == "codex" and role in ("image", "primary"):
            body = f"[mock image-plan for {tool}] prompt={prompt[:80]!r}"
        else:
            body = f"[mock text from {tool}/{role}] {prompt[:120]}"
        return Result(tool=tool, text=body, cost_usd=0.0,
                      latency_ms=self.delay_ms, meta={"role": role})

class HTTPRunner:
    def __init__(self, clients: dict[str, object]):
        self.clients = clients

    def run(self, tool: str, prompt: str, *, role: str = "primary") -> Result:
        if tool not in self.clients:
            raise KeyError(f"no client for {tool}")
        c = self.clients[tool]
        comp = c.complete(prompt)
        cost = 0.0
        if hasattr(c, "cost_in") and hasattr(c, "cost_out"):
            cost = (comp.prompt_tokens * c.cost_in + comp.completion_tokens * c.cost_out) / 1e6
        return Result(tool=tool, text=comp.text, cost_usd=cost,
                      latency_ms=comp.latency_ms, meta={"role": role})

_IMG_KW = re.compile(
    r"\b(images?|assets?|sprites?|icons?|mockups?|illustrations?|logos?|banners?|textures?|diagrams?)\b", re.I)

@dataclass
class JointResult:
    route: Route
    subtasks: list[tuple[str, str, Result]]    # (label, tool, result)
    total_cost_usd: float
    wall_ms: float
    merged: str

class Orchestrator:
    def __init__(self, runner: Runner, portfolio=None, learned=None):
        self.runner = runner
        self.portfolio = portfolio
        self.learned = learned

    def run(self, task: Task) -> JointResult:
        r = route(task, self.portfolio, self.learned)
        t0 = time.perf_counter()

        if r.assist is None:
            res = self.runner.run(r.primary, task.text, role="primary")
            return JointResult(
                route=r,
                subtasks=[("primary", r.primary, res)],
                total_cost_usd=res.cost_usd,
                wall_ms=(time.perf_counter() - t0) * 1000.0,
                merged=res.text,
            )

        img_prompt = self._image_prompt(task.text)
        code_prompt = task.text

        img = self.runner.run(r.primary, img_prompt, role="image")
        code = self.runner.run(r.assist, code_prompt, role="code")

        merged = (
            f"# assets ({r.primary})\n{img.text}\n\n"
            f"# code ({r.assist})\n{code.text}"
        )
        return JointResult(
            route=r,
            subtasks=[("image", r.primary, img), ("code", r.assist, code)],
            total_cost_usd=img.cost_usd + code.cost_usd,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            merged=merged,
        )

    @staticmethod
    def _image_prompt(text: str) -> str:
        hits = sorted({m.group(0).lower() for m in _IMG_KW.finditer(text)})
        if not hits:
            return f"Generate a diagram suitable for: {text}"
        return f"Generate image assets ({', '.join(hits)}) for: {text}"
