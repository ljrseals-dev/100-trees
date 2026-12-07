"""Bench harness: OpenAI-compatible or mock backends; latency + probe pass-rate."""
from __future__ import annotations

import random
import re as _re
import time
from dataclasses import dataclass
from typing import Protocol

from . import probes as _probes
from .probes import Probe
from .coding import MOCK_ANSWERS, MOCK_WRONG

@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float

class Client(Protocol):
    def complete(self, prompt: str, max_tokens: int = 256) -> Completion: ...

class MockClient:
    """Deterministic. Latency scales with prompt length. Answers needle/multihop."""
    def __init__(self, base_ms: float = 40.0, ms_per_1k_tok: float = 6.0, seed: int = 0):
        self.base_ms = base_ms
        self.ms_per_1k = ms_per_1k_tok
        self.rng = random.Random(seed)

    def complete(self, prompt: str, max_tokens: int = 256) -> Completion:
        est = len(prompt.split()) * 1.3
        latency = self.base_ms + self.ms_per_1k * est / 1000.0 + self.rng.random() * 5
        time.sleep(latency / 1000.0)

        ans = "I don't know."
        if "SECRET CODE:" in prompt:
            tail = prompt.split("SECRET CODE:")[1]
            ans = tail.split()[0].strip(". ")
        elif "Who is the oldest?" in prompt and "older than" in prompt:
            edges = []
            for line in prompt.split("."):
                if "older than" in line:
                    a, b = line.split("older than")
                    edges.append((a.strip().split()[-1], b.strip().split()[0]))
            has_incoming = {b for _, b in edges}
            roots = [a for a, _ in edges if a not in has_incoming]
            ans = roots[0] if roots else "unknown"
        elif "Rename" in prompt and "->" in prompt:
            old, new = prompt.split("Rename")[1].split("->")
            old = old.strip().split()[-1].strip("` ")
            new = new.strip().split()[0].strip("` ")
            ans = prompt.replace(old, new)
        else:
            ans = "ok " + prompt[-80:].replace("\n", " ")

        out_tokens = max(1, len(ans.split()))
        return Completion(
            text=ans,
            prompt_tokens=int(est),
            completion_tokens=out_tokens,
            latency_ms=latency,
        )

class HTTPClient:
    """OpenAI-compatible /v1/chat/completions. Works with vLLM, llama.cpp server, ollama."""
    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 120.0):
        import httpx
        self._httpx = httpx
        self.base = base_url.rstrip("/")
        self.model = model
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.timeout = timeout

    def complete(self, prompt: str, max_tokens: int = 256) -> Completion:
        t0 = time.perf_counter()
        r = self._httpx.post(
            f"{self.base}/v1/chat/completions",
            headers=self.headers,
            timeout=self.timeout,
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
            },
        )
        r.raise_for_status()
        body = r.json()
        text = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})
        return Completion(
            text=text,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

class CodingMockClient:
    """Deterministic coder: perfect | broken | random. Used to self-test the harness."""
    def __init__(self, mode: str = "perfect", seed: int = 0):
        self.mode = mode
        self.rng = random.Random(seed)

    def complete(self, prompt: str, max_tokens: int = 512) -> Completion:
        m = _re.search(r"TASK_ID:\s*(\S+)", prompt)
        tid = m.group(1) if m else ""
        if self.mode == "perfect":
            text = MOCK_ANSWERS.get(tid, "```\n```")
        elif self.mode == "broken":
            text = MOCK_WRONG.get(tid, "```\n```")
        elif self.mode == "random":
            text = (MOCK_ANSWERS if self.rng.random() < 0.5 else MOCK_WRONG).get(tid, "```\n```")
        else:
            text = "```\n```"
        return Completion(
            text=text,
            prompt_tokens=int(len(prompt.split()) * 1.3),
            completion_tokens=max(1, len(text.split())),
            latency_ms=50.0 + self.rng.random() * 20.0,
        )

# ------------------------------------------------------------------ #
# Probes (registry lives in probes.py) + grading
# ------------------------------------------------------------------ #

@dataclass
class ProbeResult:
    probe: str
    ctx: int
    passed: bool
    latency_ms: float
    tok_s: float
    prompt_tokens: int
    completion_tokens: int

def make_probes(which: list[str], *, contexts=(8192, 32768, 65536)) -> list[Probe]:
    return _probes.make_many(which, contexts=contexts)

def _grade(p: Probe, text: str) -> bool:
    t = text.strip()
    if p.kind == "exact":
        return t.strip(". \n") == p.expected
    return p.expected.lower() in t.lower()

def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = max(0, min(len(s) - 1, int(round(q * (len(s) - 1)))))
    return s[k]

def run_probes(
    client: Client,
    probes: list[Probe],
    *,
    runs: int = 3,
    max_tokens: int = 64,
    ctx_for: dict[str, int] | None = None,
) -> dict[str, dict[str, list[ProbeResult]]]:
    """Returns {probe_name: {ctx_label: [ProbeResult, ...]}} with one run per repeat."""
    out: dict[str, dict[str, list[ProbeResult]]] = {}
    for p in probes:
        ctx = (ctx_for or {}).get(p.name, len(p.prompt.split()) * 1.3)
        ctx = int(ctx)
        bucket = out.setdefault(p.name, {}).setdefault(str(ctx), [])
        for _ in range(runs):
            c = client.complete(p.prompt, max_tokens=max_tokens)
            tok_s = c.completion_tokens / max(c.latency_ms / 1000.0, 1e-6)
            bucket.append(ProbeResult(
                probe=p.name, ctx=ctx, passed=_grade(p, c.text),
                latency_ms=c.latency_ms, tok_s=tok_s,
                prompt_tokens=c.prompt_tokens, completion_tokens=c.completion_tokens,
            ))
    return out

def summarize(results: dict[str, dict[str, list[ProbeResult]]]) -> dict:
    rows = []
    for probe, by_ctx in results.items():
        for ctx_label, runs in by_ctx.items():
            lats = [r.latency_ms for r in runs]
            tps = [r.tok_s for r in runs]
            rows.append({
                "probe": probe,
                "ctx": int(ctx_label),
                "runs": len(runs),
                "pass_rate": sum(r.passed for r in runs) / len(runs),
                "lat_p50": _pct(lats, 0.50),
                "lat_p95": _pct(lats, 0.95),
                "tok_s_p50": _pct(tps, 0.50),
            })
    return {"rows": rows}
