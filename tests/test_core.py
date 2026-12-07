from ctree.core import (
    classify, route, kv_bytes, bandwidth_model, compare_specs, ModelSpec,
)

def test_classify_code():
    t = classify("refactor this python repo and fix the bug")
    assert t.involves_code and not t.involves_images

def test_classify_images():
    t = classify("make sprites and a logo for onboarding")
    assert t.involves_images and not t.involves_code

def test_route_code_to_claude():
    r = route(classify("refactor the auth module and add tests"))
    assert r.primary == "claude-code"

def test_route_image_to_codex():
    r = route(classify("generate UI mockups for the dashboard"))
    assert r.primary == "codex"

def test_route_general_cheap_to_oss():
    r = route(classify("quick summarize of these notes", budget="tight"))
    assert r.primary == "oss-moe"

def test_route_split_image_and_code():
    r = route(classify("write the api and generate sprites for the demo"))
    assert r.primary == "codex" and r.assist == "claude-code"

def test_kv_gqa_vs_mqa():
    base = ModelSpec(attn="gqa", kv_heads=8)
    mqa = ModelSpec(attn="mqa", kv_heads=8)
    assert kv_bytes(mqa, 32768) * 8 == kv_bytes(base, 32768)

def test_kv_sliding_caps():
    s = ModelSpec(attn="sliding", window=4096)
    assert kv_bytes(s, 8192) == kv_bytes(s, 4096)

def test_kv_mla_scale():
    g = ModelSpec(attn="gqa")
    m = ModelSpec(attn="mla", mla_factor=0.125)
    assert kv_bytes(m, 65536) == int(kv_bytes(g, 65536) * 0.125)

def test_tok_s_decreases_with_ctx():
    s = ModelSpec()
    a = bandwidth_model(s, 8192).tok_s
    b = bandwidth_model(s, 131072).tok_s
    assert a > b

def test_verdict_transitions():
    # 128k on 24 GB: KV is ~17 GB (~0.72 of VRAM), so it fits; the cliff needs a smaller card.
    s = ModelSpec()
    assert bandwidth_model(s, 8192, vram_gb=24).verdict == "comfortable"
    assert bandwidth_model(s, 131072, vram_gb=24).verdict == "fits"
    assert bandwidth_model(s, 131072, vram_gb=8).verdict in {"spills (KV -> RAM)", "cliff (KV >> VRAM)"}

def test_compare_has_all_variants():
    out = compare_specs(ModelSpec(), [8192, 32768])
    assert set(out) == {"gqa", "mqa", "mla", "sliding"}
    for v in out.values():
        assert len(v) == 2
