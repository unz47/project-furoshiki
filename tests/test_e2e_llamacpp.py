"""End-to-end pipeline on a tiny random Ergo, using real llama.cpp binaries.

Runs only when FUROSHIKI_LLAMA_BIN points at a llama.cpp build/bin directory that
contains furoshiki-route-dump (tools/route-dump/build.sh) and gguf-py is importable.
CI runs it in .github/workflows/e2e.yml.

The tiny model has 8 "dead" experts per layer that the router can never select.
The whole pipeline must discover that from routing statistics alone, prune exactly
those, and reproduce the original logits (KL ~ 0, top-1 agreement 100%).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

BIN = os.environ.get("FUROSHIKI_LLAMA_BIN")
ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(
    not BIN or not (Path(BIN) / "furoshiki-route-dump").exists(),
    reason="set FUROSHIKI_LLAMA_BIN to a llama.cpp build with furoshiki-route-dump",
)

JA = "吾輩は猫である。名前はまだ無い。プログラムを書くのは楽しいです。日本語の文章をたくさん用意します。" * 40
EN = "The quick brown fox jumps over the lazy dog. Compression of large language models is active research. " * 40
CODE = "def add(a, b):\n    return a + b\n\nfor i in range(10):\n    print(add(i, i * 2))\n" * 60


def run(*args, **kw):
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True, **kw)
    assert r.returncode == 0, f"{args[0]} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    return r.stdout


def furoshiki(*args):
    return run(sys.executable, "-m", "furoshiki.cli", *args)


def test_pipeline(tmp_path):
    pytest.importorskip("gguf")
    b = Path(BIN)
    for name, text in (("ja", JA), ("code", CODE), ("en", EN)):
        (tmp_path / f"{name}.txt").write_text(text)
    model = tmp_path / "tiny.gguf"
    run(sys.executable, ROOT / "scripts" / "make_tiny_ergo.py", model, "--dead-experts", "8", "--norm-scale")

    # 1. routing statistics
    frst = tmp_path / "routes.frst"
    run(b / "furoshiki-route-dump", "-m", model, "-c", "128", "-t", "2", "--with-norms", "--max-tokens", "1024",
        "--domain", f"ja={tmp_path / 'ja.txt'}", "--domain", f"code={tmp_path / 'code.txt'}",
        "--domain", f"en={tmp_path / 'en.txt'}", "--out", frst)
    stats = tmp_path / "stats.npz"
    furoshiki("stats-import", frst, "--out", stats)

    from furoshiki.profiler.frst import load_frst
    st, _ = load_frst(frst)
    assert st.layer_ids == [1, 2, 3]
    for i, _d in enumerate(st.domains):
        assert np.allclose(st.count[i].sum(1), st.tokens[i] * 4)                 # top-4
        assert np.allclose(st.gate_sum[i].sum(1), st.tokens[i] * 8 ** 0.5, rtol=1e-4)
        assert st.count[i][:, 8:].sum() == 0                                     # dead experts never routed
        g = st.gate_sum[i][:, :8]
        ratio = st.reap_sum[i][:, :8] / np.where(g > 0, g, 1)
        expect = (1 + np.arange(8) / 8) * 16.0                                   # (1 + j/8) * sqrt(256)
        assert np.allclose(ratio[g > 0], np.broadcast_to(expect, ratio.shape)[g > 0], rtol=1e-3)

    # 2. plan from the statistics alone: must keep exactly the live experts
    plan = tmp_path / "plan.json"
    furoshiki("plan", stats, "--arch", ROOT / "tests" / "fixtures" / "tiny-ergo.yaml", "--total", "24",
              "--uniform", "--min-keep", "4", "--criterion", "mass", "--out", plan)
    keep = json.loads(plan.read_text())["keep"]
    assert all(ids == list(range(8)) for ids in keep.values()), keep

    # 3. prune the GGUF and compare logits with the original
    pruned = tmp_path / "pruned.gguf"
    furoshiki("prune-gguf", model, pruned, "--plan", plan)
    evaltxt = tmp_path / "eval.txt"
    evaltxt.write_text(JA * 2)
    base = tmp_path / "base.kld"
    run(b / "llama-perplexity", "-m", model, "-f", evaltxt, "-c", "128", "-t", "2", "--kl-divergence-base", base)
    res = json.loads(furoshiki("kld", "--bin", b / "llama-perplexity", "--model", pruned, "--text", evaltxt,
                               "--base-logits", base, "--", "-c", "128", "-t", "2"))
    assert abs(res["kld_mean"]) < 1e-5 and res["top1_agreement_pct"] == 100.0

    # 4. imatrix + recipe quantization: every tensor gets the recipe's type
    calib = tmp_path / "calib.txt"
    calib.write_text(JA + CODE + EN)
    imat = tmp_path / "imatrix.gguf"
    run(b / "llama-imatrix", "-m", pruned, "-f", calib, "-c", "128", "-t", "2", "-o", imat)
    types = tmp_path / "types.txt"
    out = tmp_path / "q.gguf"
    cmd = furoshiki("quant-args", ROOT / "tests" / "fixtures" / "tiny-recipe.yaml", "--src", pruned, "--dst", out,
                    "--imatrix", imat, "--types-out", types, "--bin", b / "llama-quantize", "--threads", "2")
    subprocess.run(cmd, shell=True, check=True, capture_output=True)

    import gguf
    got = {t.name: t.tensor_type.name for t in gguf.GGUFReader(str(out)).tensors}
    assert got["blk.2.ffn_up_exps.weight"] == "IQ2_XXS"
    assert got["blk.1.ffn_down_exps.weight"] == "Q4_K" and got["blk.3.ffn_down_exps.weight"] == "Q4_K"
    assert got["blk.2.ffn_up_shexp.weight"] == "Q4_K" and got["blk.1.attn_qkv.weight"] == "Q8_0"
    assert got["blk.2.ffn_gate_inp.weight"] == "F32"
    q = json.loads(furoshiki("kld", "--bin", b / "llama-perplexity", "--model", out, "--text", evaltxt,
                             "--base-logits", base, "--", "-c", "128", "-t", "2"))
    assert 0 < q["kld_mean"] < 1.0
