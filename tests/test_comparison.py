from ctree.comparison import run_suite, build_report, to_markdown
from ctree.bench import CodingMockClient

def test_pair_perfect_vs_broken():
    clients = {
        "good": CodingMockClient("perfect", seed=1),
        "bad": CodingMockClient("broken", seed=2),
    }
    trials = run_suite(clients, [1024], runs=2)
    rep = build_report("coding", trials, [1024], k_values=[1, 3])
    assert rep.tools["good"].pass_rate == 1.0
    assert rep.tools["bad"].pass_rate == 0.0
    pc = rep.pairs[0]
    assert pc.significant and pc.winner == "good"
    assert pc.a_pass_b_fail > 0 and pc.a_fail_b_pass == 0

def test_three_way_ranking():
    clients = {
        "a": CodingMockClient("perfect", seed=1),
        "b": CodingMockClient("random", seed=2),
        "c": CodingMockClient("broken", seed=3),
    }
    trials = run_suite(clients, [1024], runs=3)
    rep = build_report("coding", trials, [1024], k_values=[1])
    assert rep.bradley_terry["a"] > rep.bradley_terry["c"]

def test_pareto_includes_perfect():
    clients = {
        "good": CodingMockClient("perfect", seed=1),
        "bad": CodingMockClient("broken", seed=2),
    }
    trials = run_suite(clients, [1024], runs=2)
    rep = build_report("coding", trials, [1024], k_values=[1])
    assert "good" in rep.pareto

def test_markdown_renders():
    clients = {"a": CodingMockClient("perfect"), "b": CodingMockClient("broken")}
    trials = run_suite(clients, [1024], runs=1)
    md = to_markdown(build_report("coding", trials, [1024]))
    assert "pass@1" in md and "Head-to-head" in md and "Bradley-Terry" in md
