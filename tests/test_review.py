"""Placeholder: replace with the real test_review.py."""
from ctree.review import Finding, parse_findings, reconcile


def test_parse_and_reconcile_basic():
    t = '[{"severity":"high","file":"a.py","line":3,"claim":"x"}]'
    fs = parse_findings(t, "a") + parse_findings(t, "b")
    assert len(reconcile(fs, min_support=2)) == 1
    assert reconcile(parse_findings(t, "a"), min_support=2) == []
