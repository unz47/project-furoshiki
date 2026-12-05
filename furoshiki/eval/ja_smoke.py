"""Run the Japanese smoke set and compare two runs."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from .client import Profile, chat

DATA = Path(__file__).parent / "data" / "ja_smoke.yaml"

_JA = re.compile(r"[぀-ヿ㐀-䶿一-鿿ｦ-ﾟ]")
_LATIN = re.compile(r"[A-Za-z]")
_BULLET = re.compile(r"^\s*(?:[-*・•]|\d+[.)．、])\s+", re.M)


def ja_ratio(text: str) -> float:
    """Share of Japanese characters among Japanese + Latin letters."""
    ja = len(_JA.findall(text))
    lat = len(_LATIN.findall(text))
    return ja / (ja + lat) if (ja + lat) else 0.0


def _strip_fences(text: str) -> str:
    m = re.search(r"```(?:[a-zA-Z]+)?\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def extract_json(text: str) -> dict | None:
    body = _strip_fences(text)
    start = body.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(body)):
            if body[i] == "{":
                depth += 1
            elif body[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(body[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = body.find("{", start + 1)
    return None


def check(text: str, checks: dict) -> tuple[bool, list[str]]:
    """Return (passed, list of failed check names)."""
    t = text.strip()
    failed: list[str] = []
    if "ja_min" in checks and ja_ratio(t) < checks["ja_min"]:
        failed.append("ja_min")
    for s in checks.get("contains", []):
        if s not in t:
            failed.append(f"contains:{s}")
    if "any_of" in checks:
        hits = sum(1 for s in checks["any_of"] if s in t)
        if hits < checks.get("min_any", 1):
            failed.append("any_of")
    if "regex" in checks and not re.search(checks["regex"], t):
        failed.append("regex")
    if "max_chars" in checks and len(t) > checks["max_chars"]:
        failed.append("max_chars")
    if "json_keys" in checks or "json_equals" in checks:
        obj = extract_json(t)
        if obj is None:
            failed.append("json_parse")
        else:
            for k in checks.get("json_keys", []):
                if k not in obj:
                    failed.append(f"json_key:{k}")
            for k, v in (checks.get("json_equals") or {}).items():
                if obj.get(k) != v:
                    failed.append(f"json_equals:{k}")
    if "bullets" in checks and len(_BULLET.findall(t)) != checks["bullets"]:
        failed.append("bullets")
    return (not failed), failed


def load_items(path: Path = DATA) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))["items"]


def run_smoke(prof: Profile, out_path: str, limit: int | None = None) -> int:
    items = load_items()[: limit or None]
    rows = []
    for it in items:
        msgs = []
        if it.get("system"):
            msgs.append({"role": "system", "content": it["system"]})
        msgs.append({"role": "user", "content": it["prompt"]})
        try:
            res = chat(prof, msgs)
            ok, failed = check(res.text, it.get("checks", {}))
            row = {"id": it["id"], "cat": it["cat"], "ok": ok, "failed": failed,
                   "ja_ratio": round(ja_ratio(res.text), 3), "latency_s": round(res.latency_s, 2),
                   "usage": res.usage, "text": res.text}
        except Exception as e:  # keep going; record the error
            row = {"id": it["id"], "cat": it["cat"], "ok": False, "failed": ["error"], "error": repr(e), "text": ""}
        rows.append(row)
        mark = "PASS" if row["ok"] else "FAIL " + ",".join(row["failed"])
        print(f"[{prof.name}] {it['id']:<10} {mark}")

    summary = summarize(rows)
    report = {"profile": prof.name, "model": prof.model, "summary": summary, "items": rows}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


def summarize(rows: list[dict]) -> dict:
    cats: dict[str, list[bool]] = {}
    for r in rows:
        cats.setdefault(r["cat"], []).append(r["ok"])
    return {
        "pass": sum(r["ok"] for r in rows),
        "total": len(rows),
        "by_category": {c: f"{sum(v)}/{len(v)}" for c, v in sorted(cats.items())},
    }


def compare_reports(a_path: str, b_path: str) -> str:
    a = json.loads(Path(a_path).read_text(encoding="utf-8"))
    b = json.loads(Path(b_path).read_text(encoding="utf-8"))
    bi = {r["id"]: r for r in b["items"]}
    lines = [f"A = {a['profile']} ({a['model']})", f"B = {b['profile']} ({b['model']})", ""]
    lines.append(f"pass: A {a['summary']['pass']}/{a['summary']['total']}  B {b['summary']['pass']}/{b['summary']['total']}")
    lines.append(f"{'category':<12}{'A':>8}{'B':>8}")
    for c in sorted(set(a["summary"]["by_category"]) | set(b["summary"]["by_category"])):
        lines.append(f"{c:<12}{a['summary']['by_category'].get(c, '-'):>8}{b['summary']['by_category'].get(c, '-'):>8}")
    diffs = [r["id"] for r in a["items"] if r["id"] in bi and r["ok"] != bi[r["id"]]["ok"]]
    if diffs:
        lines.append("")
        lines.append("items that differ: " + ", ".join(diffs))
    return "\n".join(lines)
