import json
import pytest
from ctree.cli import main

def test_compare_models_json(capsys):
    rc = main(["compare-models", "--tool", "good=mock:perfect", "--tool", "bad=mock:broken",
        "--windows", "1024", "--runs", "2", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["tools"]["good"]["pass_rate"] == 1.0
    assert out["tools"]["bad"]["pass_rate"] == 0.0
    assert out["pairs"][0]["winner"] == "good"
    assert out["pairs"][0]["significant"] is True

def test_compare_requires_two_or_three():
    with pytest.raises(SystemExit):
        main(["compare-models", "--tool", "x=mock:perfect", "--json"])

def test_compare_writes_md(tmp_path):
    p = tmp_path / "r.md"
    rc = main(["compare-models", "--tool", "a=mock:perfect", "--tool", "b=mock:random",
        "--windows", "1024", "--runs", "1", "--md", str(p)])
    assert rc == 0 and p.is_file()
    assert "# coding comparison" in p.read_text()

def test_route_with_learned(tmp_path, capsys):
    learn_path = tmp_path / "learned.json"
    learn_path.write_text(json.dumps({
        "version": 1,
        "multipliers": {"oss-moe": {"involves_code": 0.95},
        "claude-code": {"involves_code": 0.1}},
    }))
    main(["route", "refactor the auth module", "--learn", str(learn_path), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["primary"] == "oss-moe"

def test_probe_list(capsys):
    assert main(["probe", "list"]) == 0
    out = capsys.readouterr().out
    assert "needle" in out and "multihop" in out and "refactor" in out

def test_snapshot_roundtrip(tmp_path, capsys):
    p = tmp_path / "s.json"
    assert main(["snapshot", "save", "--path", str(p)]) == 0
    capsys.readouterr()
    rc = main(["snapshot", "diff", "--path", str(p), "--json"])
    rows = json.loads(capsys.readouterr().out)
    assert rc == 0 and all(r["status"] == "ok" for r in rows)

def test_run_mock(capsys):
    assert main(["run", "write api and generate sprites for the demo",
        "--backend", "mock", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["route"]["primary"] == "codex"
    assert out["route"]["assist"] == "claude-code"
    assert "# assets" in out["merged"]

def test_sweep_json(capsys):
    assert main(["sweep", "--contexts", "65536", "--bw-ram", "80", "--bw-vram", "900",
        "--vram-gb", "24", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "rows" in out and "survivors" in out

def test_review_mock(capsys):
    assert main(["review", "refactor the auth module"]) == 0
    assert "author: claude-code" in capsys.readouterr().out

def test_review_bench_mock(capsys):
    assert main(["review-bench", "--tool", "claude-code=mock:0.9:0.3",
        "--tool", "codex=mock:0.7:0.3", "--tool", "oss-moe=mock:0.5:0.3",
        "--runs", "3"]) == 0
    out = capsys.readouterr().out
    assert "recall" in out and "claude-code+codex+oss-moe@2" in out
