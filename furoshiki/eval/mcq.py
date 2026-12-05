"""Multiple-choice accuracy (JMMLU and similar) over an OpenAI-compatible endpoint.

Input is JSONL with one item per line::

    {"question": "...", "choices": ["...", "...", "...", "..."], "answer": "B", "subject": "..."}

``answer`` may be a letter or a 0-based index. Use :func:`csv_to_jsonl` to
convert a CSV whose column layout you have checked (benchmark files differ in
whether they carry a header row). Benchmark data is not redistributed here;
download it under its own license.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from .client import Profile, chat

LETTERS = "ABCDEFGH"

PROMPT = (
    "次の多肢選択問題に答えてください。正しい選択肢の記号（{letters}のいずれか）を1文字だけ出力してください。\n\n"
    "問題: {question}\n{options}\n\n答え:"
)


def format_prompt(item: dict) -> str:
    n = len(item["choices"])
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(item["choices"]))
    return PROMPT.format(letters="・".join(LETTERS[:n]), question=item["question"], options=opts)


def parse_letter(text: str, n: int) -> str | None:
    allowed = LETTERS[:n]
    t = text.strip().translate(str.maketrans("ＡＢＣＤＥＦＧＨ", "ABCDEFGH"))
    m = re.match(rf"^\(?([{allowed}])\b", t)
    if m:
        return m.group(1)
    m = re.search(rf"(?:答え|正解|answer)\s*[:：は]?\s*\(?([{allowed}])\b", t, re.I)
    if m:
        return m.group(1).upper()
    m = re.search(rf"\b([{allowed}])\b", t)
    return m.group(1) if m else None


def gold_letter(item: dict) -> str:
    a = item["answer"]
    if isinstance(a, int) or (isinstance(a, str) and a.isdigit()):
        return LETTERS[int(a)]
    return str(a).strip().upper()


def run_mcq(prof: Profile, data_path: str, out_path: str, limit: int | None = None) -> int:
    items = [json.loads(l) for l in Path(data_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    items = items[: limit or None]
    rows, correct = [], 0
    for i, it in enumerate(items):
        res = chat(prof, [{"role": "user", "content": format_prompt(it)}])
        pred = parse_letter(res.text, len(it["choices"]))
        ok = pred == gold_letter(it)
        correct += ok
        rows.append({"i": i, "subject": it.get("subject"), "pred": pred, "gold": gold_letter(it), "ok": ok})
        if (i + 1) % 20 == 0:
            print(f"[{prof.name}] {i + 1}/{len(items)} acc={correct / (i + 1):.3f}")
    by_subj: dict[str, list[bool]] = {}
    for r in rows:
        by_subj.setdefault(r["subject"] or "-", []).append(r["ok"])
    summary = {
        "accuracy": correct / len(rows) if rows else 0.0,
        "n": len(rows),
        "by_subject": {k: round(sum(v) / len(v), 3) for k, v in sorted(by_subj.items())},
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps({"profile": prof.name, "summary": summary, "items": rows}, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


def csv_to_jsonl(
    csv_path: str,
    out_path: str,
    question_col: int = 0,
    choice_cols: tuple[int, ...] = (1, 2, 3, 4),
    answer_col: int = 5,
    has_header: bool = False,
    subject: str | None = None,
) -> int:
    """Convert a CSV benchmark file. Check the column layout of your copy first."""
    n = 0
    with open(csv_path, newline="", encoding="utf-8") as f, open(out_path, "a", encoding="utf-8") as out:
        rdr = csv.reader(f)
        if has_header:
            next(rdr, None)
        for row in rdr:
            if not row:
                continue
            item = {
                "question": row[question_col],
                "choices": [row[c] for c in choice_cols],
                "answer": row[answer_col].strip(),
                "subject": subject or Path(csv_path).stem,
            }
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
            n += 1
    return n
