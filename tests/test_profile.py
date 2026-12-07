from ctree.profile import fit
from ctree.core import ModelSpec, bandwidth_model

def _make_trace(spec, true_ram, true_vram, ctxs, vram_gb=24.0, overlap=False):
    return [{"ctx": c,
        "tok_s": bandwidth_model(spec, c, bw_ram_gbs=true_ram,
        bw_vram_gbs=true_vram, vram_gb=vram_gb,
        overlap=overlap).tok_s}
        for c in ctxs]

def test_fit_recovers_ram():
    spec = ModelSpec()
    trace = _make_trace(spec, 120.0, 900.0, [8192, 16384, 32768])
    out = fit(trace, spec, vram_gb=24.0, overlap=False,
        ram_grid=[20, 40, 80, 120, 160, 240, 320])
    assert 90 <= out["fit"]["bw_ram_gbs"] <= 160

def test_fit_requires_data():
    import pytest
    with pytest.raises(ValueError):
        fit([], ModelSpec())

def test_residuals_present():
    spec = ModelSpec()
    trace = _make_trace(spec, 80.0, 900.0, [8192, 32768])
    out = fit(trace, spec, vram_gb=24.0)
    assert len(out["residuals"]) == 2
