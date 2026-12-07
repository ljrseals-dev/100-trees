from ctree.runner import MockRunner, Orchestrator
from ctree.core import classify

def test_single_tool_run():
    o = Orchestrator(MockRunner(delay_ms=0))
    jr = o.run(classify("refactor the auth module"))
    assert jr.route.primary == "claude-code"
    assert jr.route.assist is None
    assert len(jr.subtasks) == 1
    assert "claude-code" in jr.merged or "claude-code" in jr.subtasks[0][1]

def test_split_run():
    o = Orchestrator(MockRunner(delay_ms=0))
    jr = o.run(classify("write the api and generate sprites for the demo"))
    assert jr.route.primary == "codex" and jr.route.assist == "claude-code"
    roles = {lbl for lbl, _, _ in jr.subtasks}
    assert roles == {"image", "code"}
    assert "# assets" in jr.merged and "# code" in jr.merged

def test_image_prompt_augmented():
    p = Orchestrator._image_prompt("make sprites for onboarding")
    assert "sprites" in p.lower() and "Generate image assets" in p
