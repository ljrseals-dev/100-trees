from ctree.bench import MockClient, make_probes, run_probes, summarize

def test_mock_needle_passes():
    c = MockClient()
    p = make_probes(["needle"])[0]
    r = run_probes(c, [p], runs=1)[p.name][str(int(len(p.prompt.split()) * 1.3))][0]
    assert r.passed

def test_mock_multihop_passes():
    c = MockClient()
    p = [x for x in make_probes(["multihop"]) if x.name == "multihop"][0]
    r = run_probes(c, [p], runs=1)[p.name]
    assert next(iter(r.values()))[0].passed

def test_summary_shape():
    c = MockClient()
    ps = make_probes(["needle"])
    s = summarize(run_probes(c, ps, runs=2))
    assert all("pass_rate" in row for row in s["rows"])
    assert all(row["runs"] == 2 for row in s["rows"])
