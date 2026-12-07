from ctree.snapshot import save, load, diff

def _mk(tok_s_list):
    return {"points": [{"ctx": c, "tok_s": t, "verdict": "ok"}
        for c, t in zip([8192, 32768], tok_s_list)]}

def test_save_load(tmp_path):
    p = tmp_path / "s.json"
    save(_mk([10.0, 5.0]), p)
    got = load(p)
    assert got["points"][0]["tok_s"] == 10.0

def test_diff_ok_regression_improvement():
    prev = _mk([10.0, 5.0])
    cur = _mk([10.2, 4.0])
    rows = diff(prev, cur, tok_s_tol=0.05)
    assert rows[0]["status"] == "ok"
    assert rows[1]["status"] == "regression"

def test_diff_new_removed():
    rows = diff({"points": [{"ctx": 8192, "tok_s": 1.0, "verdict": "ok"}]},
        {"points": [{"ctx": 16384, "tok_s": 1.0, "verdict": "ok"}]})
    assert {r["status"] for r in rows} == {"new", "removed"}
