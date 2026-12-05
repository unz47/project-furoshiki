import json

import pytest

import furoshiki.calib.agent_traces as at
from furoshiki.eval.agent import load_tasks

CHATML_TOOLS = """{% for m in messages %}<|im_start|>{{ m.role }}
{% if m.content %}{{ m.content }}{% endif %}{% for c in m.tool_calls or [] %}<tool_call>{{ {'name': c.function.name, 'arguments': c.function.arguments} | tojson }}</tool_call>{% endfor %}<|im_end|>
{% endfor %}"""


def test_builtin_tasks_validate():
    t = load_tasks()[0]
    assert at.validate_task(t) == (True, "ok")


@pytest.mark.parametrize("mutate,reason", [
    (lambda t: t.update(fixed={k: v for k, v in t["files"].items() if not k.startswith("tests/")}),
     "fix does not pass"),
    (lambda t: t.update(files=dict(t["files"], **t["fixed"])), "tests already pass"),
    (lambda t: t["fixed"].update({"tests/x.py": ""}), "fix touches tests"),
    (lambda t: t["files"].update({"../evil.py": ""}), "bad path"),
])
def test_invalid_tasks_rejected(mutate, reason):
    t = json.loads(json.dumps(load_tasks()[0]))
    mutate(t)
    ok, why = at.validate_task(t)
    assert not ok and why.startswith(reason)


def test_synthesize_keeps_only_valid(tmp_path, monkeypatch):
    good = load_tasks()[1]
    replies = iter([
        "これは課題です " + json.dumps({k: good[k] for k in ("instruction", "files", "fixed")}, ensure_ascii=False),
        "not json at all",
        "```json\n" + json.dumps({"instruction": "x", "files": good["files"], "fixed": good["files"]}) + "\n```",
        json.dumps({k: good[k] for k in ("instruction", "files", "fixed")}),  # duplicate
    ] * 3)

    class R:
        def __init__(self, t):
            self.text = t
    monkeypatch.setattr(at, "chat", lambda prof, msgs, **kw: R(next(replies)))
    prof = type("P", (), {"model": "fake"})()
    out = tmp_path / "tasks.jsonl"
    made = at.synthesize_tasks(prof, n=3, out_path=str(out), max_attempts=8)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert made == 1 and len(rows) == 1 and rows[0]["id"].startswith("syn-")


def test_render_traces_with_template_and_generic(tmp_path):
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "直して"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "x = 1"},
    ]
    tr = tmp_path / "t.jsonl"
    tr.write_text("\n".join([json.dumps({"success": True, "messages": msgs, "tools": []}, ensure_ascii=False),
                             json.dumps({"success": False, "messages": msgs}, ensure_ascii=False)]))
    out = tmp_path / "calib.txt"
    r = at.render_traces(str(tr), str(out), template=CHATML_TOOLS)
    text = out.read_text()
    assert r["rendered"] == 1 and r["skipped_failed"] == 1 and r["generic_fallback"] == 0
    assert '<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>' in text
    assert "<|im_start|>tool\nx = 1" in text
    r2 = at.render_traces(str(tr), str(out), template=None, only_success=False)
    assert r2["rendered"] == 2 and "<|assistant|>" in out.read_text()


def test_render_holdout_is_disjoint(tmp_path):
    lines = []
    for i in range(20):
        msgs = [{"role": "user", "content": f"task-{i:02d}"}]
        lines.append(json.dumps({"success": True, "messages": msgs}))
    tr = tmp_path / "t.jsonl"
    tr.write_text("\n".join(lines))
    r = at.render_traces(str(tr), str(tmp_path / "c.txt"), eval_out=str(tmp_path / "e.txt"), eval_fraction=0.2)
    assert r["calib_transcripts"] == 16 and r["eval_transcripts"] == 4
    import re
    c = set(re.findall(r"task-\d+", (tmp_path / "c.txt").read_text()))
    e = set(re.findall(r"task-\d+", (tmp_path / "e.txt").read_text()))
    assert len(c) == 16 and len(e) == 4 and not (c & e)
