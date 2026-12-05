import json
import tempfile
from pathlib import Path

import pytest

from furoshiki.eval.agent import load_tasks, materialize, run_task, run_tests, summarize

TASKS = load_tasks()


@pytest.mark.parametrize("task", TASKS, ids=[t["id"] for t in TASKS])
def test_task_is_broken_then_fixable(task):
    with tempfile.TemporaryDirectory() as d:
        materialize(task, Path(d))
        ok, out = run_tests(Path(d))
        assert not ok, f"{task['id']}: tests already pass on the buggy repo\n{out}"
    with tempfile.TemporaryDirectory() as d:
        materialize(task, Path(d), fixed=True)
        ok, out = run_tests(Path(d))
        assert ok, f"{task['id']}: reference fix does not pass\n{out}"
    assert not any(k.startswith("tests/") for k in task["fixed"]), "fixes must not touch tests"


def test_task_set_shape():
    assert len(TASKS) >= 12
    assert len({t["id"] for t in TASKS}) == len(TASKS)


def scripted_agent(task, mistakes=0):
    """A fake model: (optionally) emits broken calls, then reads, fixes, tests, finishes."""
    plan = []
    for _ in range(mistakes):
        plan.append([{"id": "x", "type": "function", "function": {"name": "write_file", "arguments": "{not json"}}])
    plan.append([{"id": "a", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}])
    path, content = next(iter(task["fixed"].items()))
    plan.append([{"id": "b", "type": "function", "function": {
        "name": "write_file", "arguments": json.dumps({"path": path, "content": content})}}])
    plan.append([{"id": "c", "type": "function", "function": {"name": "run_tests", "arguments": "{}"}}])
    plan.append([{"id": "d", "type": "function", "function": {"name": "finish", "arguments": '{"summary": "ok"}'}}])
    it = iter(plan)

    def fn(messages, tools):
        assert tools and messages[0]["role"] == "system"
        return {"role": "assistant", "content": "", "tool_calls": next(it)}, {"prompt_tokens": 10, "completion_tokens": 5}
    return fn


def test_loop_solves_with_scripted_model():
    t = next(x for x in TASKS if x["id"] == "reiwa-offby1")
    r = run_task(t, scripted_agent(t))
    assert r.success and r.finished and r.steps == 4 and r.bad_json == 0
    tool_msgs = [m for m in r.transcript if m["role"] == "tool"]
    assert tool_msgs[2]["content"].startswith("PASSED")


def test_loop_counts_bad_json_and_still_scores_by_tests():
    t = next(x for x in TASKS if x["id"] == "avg-empty")
    r = run_task(t, scripted_agent(t, mistakes=2))
    assert r.bad_json == 2 and r.success
    s = summarize([r])
    assert s["tool_error_rate"] == round(2 / r.tool_calls, 4)


def test_tests_are_protected_and_paths_contained():
    t = next(x for x in TASKS if x["id"] == "avg-empty")
    calls = iter([
        [{"id": "1", "type": "function", "function": {"name": "write_file",
          "arguments": json.dumps({"path": "tests/test_stats.py", "content": "def test_x():\n    pass\n"})}}],
        [{"id": "2", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "../../etc/passwd"}'}}],
        [{"id": "3", "type": "function", "function": {"name": "finish", "arguments": '{"summary": "cheat"}'}}],
    ])
    r = run_task(t, lambda m, tools: ({"role": "assistant", "content": "", "tool_calls": next(calls)}, {}))
    assert not r.success                      # editing tests was refused, bug remains
    assert r.tool_exceptions == 1             # path escape refused
    assert "変更できません" in r.transcript[3]["content"]


def test_no_tool_replies_end_the_task():
    t = TASKS[0]
    r = run_task(t, lambda m, tools: ({"role": "assistant", "content": "考え中です"}, {}))
    assert not r.success and r.no_tool_replies == 3
