from ctree.stats import (
    wilson, mcnemar_exact, pass_at_k, bootstrap_diff, pareto_front, bradley_terry,
)

def test_wilson_bounds():
    r = wilson(5, 10)
    assert r["p"] == 0.5 and r["lo"] < 0.5 < r["hi"] and r["n"] == 10

def test_wilson_zero():
    r = wilson(0, 0)
    assert r == {"p": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}

def test_mcnemar_symmetric():
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(3, 3) - 1.0) < 0.5

def test_mcnemar_significant():
    assert mcnemar_exact(20, 2) < 0.01

def test_pass_at_k_edges():
    assert pass_at_k(10, 10, 1) == 1.0
    assert pass_at_k(10, 0, 1) == 0.0
    assert pass_at_k(10, 5, 5) > 0.9
    assert pass_at_k(3, 1, 5) == 0.0 # k > n

def test_bootstrap_reports_sign():
    r = bootstrap_diff([(1.0, 0.0)] * 20)
    assert r["mean_diff"] == 1.0 and r["lo"] > 0

def test_pareto_basic():
    rows = [
        {"t": "a", "q": 1.0, "c": 1.0, "l": 1.0},
        {"t": "b", "q": 0.5, "c": 2.0, "l": 2.0}, # dominated
        {"t": "c", "q": 1.0, "c": 0.5, "l": 2.0}, # better cost
    ]
    front = {r["t"] for r in pareto_front(rows, ["c", "l"], ["q"])}
    assert front == {"a", "c"}

def test_bt_order():
    wins = {("a", "b"): 8, ("b", "a"): 2, ("a", "c"): 7, ("c", "a"): 3}
    bt = bradley_terry(wins, ["a", "b", "c"])
    assert bt["a"] > bt["b"] and bt["a"] > bt["c"]
