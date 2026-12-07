"""Paired statistics primitives: Wilson, McNemar exact, bootstrap, pass@k, BT, Pareto."""
from __future__ import annotations

import math
import random

def wilson(k: int, n: int, z: float = 1.96) -> dict:
    if n == 0:
        return {"p": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"p": p, "lo": max(0.0, center - half), "hi": min(1.0, center + half), "n": n}

def mcnemar_exact(a: int, b: int) -> float:
    """Two-sided exact McNemar. a = A pass & B fail; b = A fail & B pass."""
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)

def pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al. unbiased estimator."""
    if n < k or k <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)

def bootstrap_diff(paired: list[tuple[float, float]], iters: int = 5000, seed: int = 0) -> dict:
    """Paired bootstrap on mean(x - y). paired = [(x_i, y_i), ...]."""
    rng = random.Random(seed)
    n = len(paired)
    if n == 0:
        return {"mean_diff": 0.0, "lo": 0.0, "hi": 0.0, "p_two_sided": 1.0, "n": 0}
    diffs = [x - y for x, y in paired]
    mean_diff = sum(diffs) / n
    boots = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(iters))
    lo = boots[int(0.025 * iters)]
    hi = boots[max(0, int(0.975 * iters) - 1)]
    if mean_diff >= 0:
        p = 2 * sum(1 for b in boots if b <= 0) / iters
    else:
        p = 2 * sum(1 for b in boots if b >= 0) / iters
    return {"mean_diff": mean_diff, "lo": lo, "hi": hi,
            "p_two_sided": min(1.0, p), "n": n}

def pareto_front(rows: list[dict], minimize: list[str], maximize: list[str]) -> list[dict]:
    def dominates(a: dict, b: dict) -> bool:
        le = all(a[m] <= b[m] for m in minimize)
        ge = all(a[m] >= b[m] for m in maximize)
        strict = any(a[m] < b[m] for m in minimize) or any(a[m] > b[m] for m in maximize)
        return le and ge and strict
    return [r for r in rows if not any(dominates(o, r) for o in rows if o is not r)]

def bradley_terry(wins: dict[tuple[str, str], int], players: list[str], iters: int = 200) -> dict[str, float]:
    """MM fit. wins[(i, j)] = i beat j count."""
    w_i = {pl: sum(v for (i, _), v in wins.items() if i == pl) for pl in players}
    p = {pl: 1.0 for pl in players}
    for _ in range(iters):
        new = {}
        for i in players:
            den = 0.0
            for j in players:
                if i == j:
                    continue
                n_ij = wins.get((i, j), 0) + wins.get((j, i), 0)
                if n_ij == 0:
                    continue
                den += n_ij / (p[i] + p[j])
            new[i] = (w_i[i] / den) if den > 0 else p[i]
        s = sum(new.values()) or 1.0
        p = {k: v / s * len(players) for k, v in new.items()}
    return p
