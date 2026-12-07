import json
from ctree.learn import fit, log_outcome, Outcome, features_of, FEATURES
from ctree.core import Task

def _mk_log(tmp_path, rows):
    p = tmp_path / "outcomes.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p

def test_fit_basic(tmp_path):
    rows = [
        {"tool": "a", "success": True, "features": {"involves_code": True}},
        {"tool": "a", "success": True, "features": {"involves_code": True}},
        {"tool": "a", "success": False, "features": {"involves_code": True}},
        {"tool": "b", "success": False, "features": {"involves_code": True}},
        {"tool": "b", "success": False, "features": {"involves_code": True}},
        {"tool": "b", "success": False, "features": {"involves_code": True}},
    ]
    m = fit(_mk_log(tmp_path, rows), shrink=0.0)
    assert m["multipliers"]["a"]["involves_code"] > 0.5
    assert m["multipliers"]["b"]["involves_code"] < 0.5

def test_shrink_pulls_to_half(tmp_path):
    rows = [{"tool": "a", "success": True, "features": {"involves_code": True}}] * 10
    full = fit(_mk_log(tmp_path, rows), shrink=0.0)
    half = fit(_mk_log(tmp_path, rows), shrink=1.0)
    assert full["multipliers"]["a"]["involves_code"] > half["multipliers"]["a"]["involves_code"]
    assert abs(half["multipliers"]["a"]["involves_code"] - 0.5) < 1e-6

def test_min_count_neutral(tmp_path):
    rows = [{"tool": "a", "success": True, "features": {"involves_images": True}}]
    m = fit(_mk_log(tmp_path, rows), min_count=3)
    assert m["multipliers"]["a"]["involves_images"] == 0.5

def test_features_of_task():
    t = Task(involves_code=True, length_class="long", budget="tight")
    f = features_of(t)
    assert f["involves_code"] and f["length_long"] and f["budget_tight"]
    assert set(f) == set(FEATURES)

def test_log_outcome_roundtrip(tmp_path):
    p = tmp_path / "x.jsonl"
    log_outcome(p, Outcome(tool="a", success=True, features={"involves_code": True}))
    assert len(p.read_text().splitlines()) == 1
