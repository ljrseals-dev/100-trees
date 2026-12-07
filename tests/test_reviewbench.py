import pytest

from ctree.reviewbench import (
    CASES, SeededMockReviewer, collect, compare, conditions, evaluate, to_markdown,
)

RUNS = 20
TOOLS = ["claude-code", "codex", "oss-moe"]


@pytest.fixture(scope="module")
def scores():
    clients = {
        "claude-code": SeededMockReviewer(0.9, 0.4, seed=1, slot=0),
        "codex":       SeededMockReviewer(0.7, 0.4, seed=2, slot=1),
        "oss-moe":     SeededMockReviewer(0.5, 0.4, seed=3, slot=2),
    }
    data = collect(clients, CASES, runs=RUNS)
    return {s.label: s for s in evaluate(data, CASES, TOOLS, RUNS)}


def test_condition_count():
    assert len(conditions(TOOLS)) == 3 + 3 * 2 + 3   # singles, pairs x2, triple x3


def test_seeded_line_numbers_are_right():
    for c in CASES:
        for _, ln in c.truth:
            assert 1 < ln <= len(c.code.splitlines())


def test_single_reviewer_matches_its_skill(scores):
    s = scores
    assert abs(s["claude-code@1"].recall - 0.9) < 0.15
    assert abs(s["oss-moe@1"].recall - 0.5) < 0.15
    assert 0.2 < s["claude-code@1"].fp_per_clean < 0.6


def test_any_of_three_has_best_recall(scores):
    s = scores
    best_single = max(s[f"{t}@1"].recall for t in TOOLS)
    assert s["claude-code+codex+oss-moe@1"].recall >= best_single


def test_agreement_removes_uncorrelated_false_positives(scores):
    s = scores
    for label, sc in s.items():
        if sc.min_support >= 2:
            assert sc.precision == 1.0, label
    assert s["claude-code+codex+oss-moe@2"].fp_per_clean == 0.0
    assert (s["claude-code+codex+oss-moe@1"].fp_per_clean
            >= s["claude-code@1"].fp_per_clean)


def test_paired_comparison_and_cost(scores):
    s = scores
    c = compare(s["claude-code+codex+oss-moe@1"], s["oss-moe@1"])
    assert c["a_only"] > c["b_only"] and c["p"] < 0.01
    assert s["claude-code+codex+oss-moe@1"].cost_usd > s["oss-moe@1"].cost_usd > 0


def test_markdown_renders(scores):
    md = to_markdown(list(scores.values()), RUNS)
    assert "recall" in md and "claude-code+codex+oss-moe@2" in md
