from ctree.coding import TASKS, build_prompt, MOCK_ANSWERS, MOCK_WRONG, grade_execute

def test_all_tasks_have_metadata():
    for t in TASKS:
        assert t.task_id and t.category and t.instruction and t.expected_contains

def test_prompt_contains_id_and_scales():
    p_small = build_prompt(TASKS[0], 1024)
    p_large = build_prompt(TASKS[0], 32768)
    assert "TASK_ID: bug_fix_v1" in p_small
    assert len(p_large.split()) > 5 * len(p_small.split())

def test_perfect_answers_pass_structural():
    for t in TASKS:
        assert t.grade_structural(MOCK_ANSWERS[t.task_id]), t.task_id

def test_wrong_answers_fail_structural():
    for t in TASKS:
        assert not t.grade_structural(MOCK_WRONG[t.task_id]), t.task_id

def test_exec_bugfix_perfect():
    t = next(x for x in TASKS if x.task_id == "bug_fix_v1")
    assert grade_execute(t, MOCK_ANSWERS["bug_fix_v1"])
    assert not grade_execute(t, MOCK_WRONG["bug_fix_v1"])

def test_exec_feature_perfect():
    t = next(x for x in TASKS if x.task_id == "feature_v1")
    assert grade_execute(t, MOCK_ANSWERS["feature_v1"])
    assert not grade_execute(t, MOCK_WRONG["feature_v1"])
