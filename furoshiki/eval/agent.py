"""Agent evaluation: can the (compressed) model fix code with tools?

The model gets a small repository in a temporary directory and OpenAI-style
function tools (list_files, read_file, write_file, str_replace, run_tests,
finish). A task succeeds when the repository's tests pass at the end, whatever
the model claims. Besides success we count what breaks first under compression:
malformed tool calls, unknown tools, replies without a tool call, and steps.

The same loop records transcripts (``--traces``) that become calibration data
when run against the original model (see furoshiki.calib.agent_traces).

Model-written code runs in the temporary directory with a timeout. It is your
own model on your own machine, but treat it as untrusted: run evaluations in a
container or VM if you point this at anything you did not write.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from .client import Profile, chat_message

TASKS = Path(__file__).parent / "data" / "agent_tasks.yaml"

SYSTEM_PROMPT = (
    "あなたはソフトウェア開発を行うコーディングエージェントです。"
    "与えられたリポジトリをツールで調べ、必要な修正を行い、run_tests でテストがすべて通ることを確認してから "
    "finish を呼んでください。テストファイルは変更しないでください。"
    "1回の応答では必ずツールを呼び出してください。"
)

TOOLS = [
    {"type": "function", "function": {
        "name": "list_files", "description": "リポジトリ内のファイル一覧を返す",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "ファイルの内容を返す",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "ファイルを丸ごと書き込む（新規作成または上書き）",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "str_replace", "description": "ファイル内の文字列 old を new に1回だけ置き換える（old は一意であること）",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"},
                                                        "new": {"type": "string"}},
                       "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {
        "name": "run_tests", "description": "テストを実行して結果を返す",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "finish", "description": "作業を終了する",
        "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}}},
]

TEST_CMD = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-x"]
NUDGE = "ツールを呼び出して作業を続けてください。完了したら finish を呼んでください。"


def load_tasks(path: str | Path = TASKS) -> list[dict]:
    """YAML with a top-level ``tasks`` list, a YAML/JSON list, or JSONL (one task per line)."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        d = yaml.safe_load(text)
        if isinstance(d, dict) and "tasks" in d:
            return d["tasks"]
        if isinstance(d, list):
            return d
        if isinstance(d, dict) and "id" in d:
            return [d]
    except yaml.YAMLError:
        pass
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def materialize(task: dict, root: Path, fixed: bool = False) -> None:
    files = dict(task["files"])
    if fixed:
        files.update(task.get("fixed", {}))
    files.setdefault("conftest.py", "")  # puts the repo root on sys.path for pytest
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def run_tests(root: Path, timeout: float = 60.0) -> tuple[bool, str]:
    try:
        r = subprocess.run(TEST_CMD, cwd=root, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"テストが {timeout:.0f} 秒でタイムアウトしました"
    out = (r.stdout + r.stderr).strip()
    return r.returncode == 0, out[-4000:]


class Workspace:
    def __init__(self, root: Path, protected: set[str]):
        self.root = root
        self.protected = protected

    def _path(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if not str(p).startswith(str(self.root.resolve())):
            raise ValueError("リポジトリ外のパスは扱えません")
        return p

    def call(self, name: str, args: dict) -> tuple[str, bool]:
        """Run a tool. Returns (result text, finished?)."""
        if name == "list_files":
            files = sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*")
                           if p.is_file() and "__pycache__" not in p.parts and p.name != "conftest.py")
            return "\n".join(files), False
        if name == "read_file":
            p = self._path(args["path"])
            if not p.is_file():
                return f"エラー: {args['path']} は存在しません", False
            text = p.read_text(encoding="utf-8", errors="replace")
            return text if len(text) < 20000 else text[:20000] + "\n...(以下省略)", False
        if name == "write_file":
            if args["path"] in self.protected:
                return "エラー: テストファイルは変更できません", False
            p = self._path(args["path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(args["content"], encoding="utf-8")
            return f"{args['path']} に書き込みました（{len(args['content'])} 文字）", False
        if name == "str_replace":
            if args["path"] in self.protected:
                return "エラー: テストファイルは変更できません", False
            p = self._path(args["path"])
            if not p.is_file():
                return f"エラー: {args['path']} は存在しません", False
            text = p.read_text(encoding="utf-8")
            n = text.count(args["old"])
            if n != 1:
                return f"エラー: old が {n} 箇所に一致しました（1箇所である必要があります）", False
            p.write_text(text.replace(args["old"], args["new"], 1), encoding="utf-8")
            return "置き換えました", False
        if name == "run_tests":
            ok, out = run_tests(self.root)
            return ("PASSED\n" if ok else "FAILED\n") + out, False
        if name == "finish":
            return "終了しました", True
        raise KeyError(name)


@dataclass
class TaskResult:
    id: str
    success: bool
    steps: int = 0
    tool_calls: int = 0
    bad_json: int = 0
    unknown_tool: int = 0
    tool_exceptions: int = 0
    no_tool_replies: int = 0
    finished: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    error: str = ""
    transcript: list = field(default_factory=list)


ChatFn = Callable[[list, list], tuple[dict, dict]]  # (messages, tools) -> (assistant message, usage)


def run_task(task: dict, chat_fn: ChatFn, max_steps: int = 25) -> TaskResult:
    res = TaskResult(id=task["id"], success=False)
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="furoshiki-agent-"))
    try:
        materialize(task, tmp)
        protected = {k for k in task["files"] if k.startswith("tests/")}
        ws = Workspace(tmp, protected)
        msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": task["instruction"]}]
        nudged = 0
        while res.steps < max_steps:
            res.steps += 1
            try:
                msg, usage = chat_fn(msgs, TOOLS)
            except Exception as e:  # endpoint failure: stop this task
                res.error = repr(e)[:500]
                break
            res.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
            res.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
            calls = msg.get("tool_calls") or []
            assistant = {"role": "assistant", "content": msg.get("content") or ""}
            if calls:
                assistant["tool_calls"] = calls
            msgs.append(assistant)
            if not calls:
                res.no_tool_replies += 1
                nudged += 1
                if nudged > 2:
                    break
                msgs.append({"role": "user", "content": NUDGE})
                continue
            done = False
            for c in calls:
                res.tool_calls += 1
                fn = c.get("function", {})
                name, raw = fn.get("name", ""), fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw) if isinstance(raw, str) else dict(raw)
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be an object")
                except (json.JSONDecodeError, ValueError):
                    res.bad_json += 1
                    out = "エラー: 引数が正しいJSONオブジェクトではありません"
                else:
                    try:
                        out, fin = ws.call(name, args)
                        done = done or fin
                    except KeyError:
                        res.unknown_tool += 1
                        out = f"エラー: 不明なツール {name}"
                    except Exception as e:  # missing argument, bad path, ...
                        res.tool_exceptions += 1
                        out = f"エラー: {e!r}"[:500]
                msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": out})
            if done:
                res.finished = True
                break
        res.success, _ = run_tests(tmp)
        res.transcript = msgs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        res.seconds = round(time.time() - t0, 2)
    return res


def profile_chat_fn(prof: Profile) -> ChatFn:
    def fn(messages: list, tools: list) -> tuple[dict, dict]:
        return chat_message(prof, messages, tools=tools)
    return fn


def summarize(results: list[TaskResult]) -> dict:
    n = len(results) or 1
    calls = sum(r.tool_calls for r in results) or 1
    return {
        "success_rate": sum(r.success for r in results) / n,
        "solved": f"{sum(r.success for r in results)}/{len(results)}",
        "mean_steps": round(sum(r.steps for r in results) / n, 2),
        "tool_error_rate": round(sum(r.bad_json + r.unknown_tool + r.tool_exceptions for r in results) / calls, 4),
        "bad_json": sum(r.bad_json for r in results),
        "no_tool_replies": sum(r.no_tool_replies for r in results),
        "finished_rate": sum(r.finished for r in results) / n,
        "completion_tokens": sum(r.completion_tokens for r in results),
        "seconds": round(sum(r.seconds for r in results), 1),
    }


def run_agent_eval(prof: Profile, out_path: str, tasks_path: str | None = None, limit: int | None = None,
                   max_steps: int = 25, repeats: int = 1, traces_path: str | None = None) -> dict:
    tasks = load_tasks(tasks_path or TASKS)[: limit or None]
    fn = profile_chat_fn(prof)
    results: list[TaskResult] = []
    tr = open(traces_path, "a", encoding="utf-8") if traces_path else None
    try:
        for rep in range(repeats):
            for t in tasks:
                r = run_task(t, fn, max_steps=max_steps)
                results.append(r)
                flag = "PASS" if r.success else "FAIL"
                print(f"[{prof.name}] {t['id']:<16} {flag}  steps={r.steps} calls={r.tool_calls} "
                      f"bad_json={r.bad_json} {r.error[:60]}")
                if tr:
                    tr.write(json.dumps({"task": t["id"], "success": r.success, "repeat": rep,
                                         "messages": r.transcript, "tools": TOOLS}, ensure_ascii=False) + "\n")
    finally:
        if tr:
            tr.close()
    summary = summarize(results)
    rows = []
    for r in results:
        d = asdict(r)
        d.pop("transcript")
        rows.append(d)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps({"profile": prof.name, "model": prof.model, "summary": summary,
                                          "results": rows}, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return summary
