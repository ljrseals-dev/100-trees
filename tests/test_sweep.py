from ctree.sweep import default_specs, sweep, survivors
from ctree.core import ModelSpec

def test_default_specs_includes_variants():
    names = {s.attn for s in default_specs(ModelSpec())}
    assert {"gqa", "mqa", "mla", "sliding"} <= names

def test_mqa_survives_when_gqa_fails():
    specs = default_specs(ModelSpec())
    hw = [{"bw_ram_gbs": 80, "bw_vram_gbs": 900, "vram_gb": 8}]
    rows = sweep(specs, [131072], hw, min_tok_s=1.0, require_fits=True)
    passing = {r["spec"] for r in rows if r["ok"]}
    assert any("mqa" in s for s in passing)
    assert not any("-gqa" in s for s in passing)

def test_survivors_pick_fastest_passing():
    specs = default_specs(ModelSpec())
    hw = [{"bw_ram_gbs": 80, "bw_vram_gbs": 900, "vram_gb": 24}]
    rows = sweep(specs, [65536], hw, min_tok_s=1.0)
    sv = survivors(rows)
    assert len(sv) == 1
    assert sv[0]["winner"] is not None
