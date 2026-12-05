"""Build calibration / evaluation text from a mix YAML.

Outputs in ``out_dir``:

* ``calib.jsonl``          – {"domain", "text"} for the routing profiler
* ``calib-<domain>.txt``   – plain text, e.g. for ``llama-imatrix -f``
* ``calib-all.txt``        – all domains interleaved (imatrix over the full mix)
* ``eval-<domain>.txt``    – held-out text for ``furoshiki kld``

Sizes are counted in characters (no tokenizer dependency); Japanese is roughly
one token per 1-1.5 characters, English and code closer to 3-4.
"""

from __future__ import annotations

import glob
import json
import random
from collections.abc import Iterator
from pathlib import Path

import yaml


def _iter_hf(src: dict) -> Iterator[str]:
    try:
        from datasets import load_dataset
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("pip install datasets  (needed for hf: sources)") from e
    ds = load_dataset(src["hf"], src.get("config"), split=src.get("split", "train"), streaming=True)
    field = src.get("field", "text")
    for row in ds:
        t = row.get(field)
        if isinstance(t, str):
            yield t


def _iter_files(src: dict) -> Iterator[str]:
    paths = sorted(glob.glob(src["files"], recursive=True))
    field = src.get("field", "text")
    for p in paths:
        if p.endswith(".jsonl"):
            for line in Path(p).read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    if isinstance(obj.get(field), str):
                        yield obj[field]
        else:
            yield Path(p).read_text(encoding="utf-8", errors="ignore")


def iter_source(src: dict) -> Iterator[str]:
    if "hf" in src:
        return _iter_hf(src)
    if "files" in src:
        return _iter_files(src)
    raise ValueError(f"source needs 'hf' or 'files': {src}")


def collect_domain(cfg: dict, global_cfg: dict, rng: random.Random) -> list[str]:
    target = int(cfg["target_chars"])
    lo, hi = global_cfg.get("min_chars", 200), global_cfg.get("max_chars", 6000)
    sources = cfg["sources"]
    total_w = sum(s.get("weight", 1.0) for s in sources)
    docs: list[str] = []
    for src in sources:
        budget = int(target * src.get("weight", 1.0) / total_w)
        got = 0
        try:
            for t in iter_source(src):
                t = t.strip()
                if len(t) < lo:
                    continue
                t = t[:hi]
                docs.append(t)
                got += len(t)
                if got >= budget:
                    break
        except Exception as e:  # a missing source should not kill the whole build
            print(f"  ! skipped source {src}: {e!r}")
        print(f"  {src.get('hf') or src.get('files')}: {got:,} chars")
    rng.shuffle(docs)
    return docs


def build_calibration(config_path: str, out_dir: str, seed: int | None = None) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    rng = random.Random(cfg.get("seed", 0) if seed is None else seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frac = float(cfg.get("eval_fraction", 0.1))

    all_calib: list[tuple[str, str]] = []
    for domain, dcfg in cfg["domains"].items():
        print(f"[{domain}]")
        docs = collect_domain(dcfg, cfg, rng)
        n_eval = int(len(docs) * frac)
        eval_docs, calib_docs = docs[:n_eval], docs[n_eval:]
        (out / f"eval-{domain}.txt").write_text("\n\n".join(eval_docs), encoding="utf-8")
        (out / f"calib-{domain}.txt").write_text("\n\n".join(calib_docs), encoding="utf-8")
        all_calib += [(domain, t) for t in calib_docs]
        print(f"  -> calib {sum(map(len, calib_docs)):,} chars, eval {sum(map(len, eval_docs)):,} chars")

    rng.shuffle(all_calib)
    with open(out / "calib.jsonl", "w", encoding="utf-8") as f:
        for d, t in all_calib:
            f.write(json.dumps({"domain": d, "text": t}, ensure_ascii=False) + "\n")
    (out / "calib-all.txt").write_text("\n\n".join(t for _, t in all_calib), encoding="utf-8")
    print(f"wrote {out}")
