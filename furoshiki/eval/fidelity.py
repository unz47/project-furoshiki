"""Fidelity to the original model: KL divergence and top-1 agreement.

This wraps llama.cpp's ``llama-perplexity``, which already implements the
measurement we want:

1. Once, run the reference model and save its logits::

       llama-perplexity -m ergo-reference.gguf -f eval-ja.txt \
           --kl-divergence-base base-ja.kld

2. For every candidate::

       furoshiki kld --model candidate.gguf --text eval-ja.txt --base-logits base-ja.kld

The reference should be the highest precision you can afford (Q8_0 or the
official MXFP4 conversion). Keep separate text files per domain
(``eval-ja.txt``, ``eval-code.txt``, ``eval-en.txt``) so a regression in
Japanese cannot hide behind an average.
"""

from __future__ import annotations

import re
import subprocess

_PATTERNS = {
    "ppl_candidate": r"Mean\s+PPL\(Q\)\s*:\s*(-?[\d.]+)",
    "ppl_base": r"Mean\s+PPL\(base\)\s*:\s*(-?[\d.]+)",
    "kld_mean": r"Mean\s+KLD:\s*(-?[\d.]+)",
    "kld_p99": r"99\.0%\s+KLD:\s*(-?[\d.]+)",
    "kld_max": r"Maximum\s+KLD:\s*(-?[\d.]+)",
    "top1_agreement_pct": r"Same\s+top\s+p:\s*(-?[\d.]+)",
    "rms_delta_p_pct": r"RMS\s+Δp\s*:\s*(-?[\d.]+)",
}


def parse_kld_output(text: str) -> dict:
    out: dict[str, float] = {}
    for key, pat in _PATTERNS.items():
        m = re.search(pat, text)
        if m:
            out[key] = float(m.group(1))
    return out


def run_kld(
    perplexity_bin: str,
    base_logits: str,
    model: str,
    text_file: str,
    extra: list[str] | None = None,
    retries: int = 3,
) -> dict:
    """Run llama-perplexity in KL mode and parse its summary.

    llama.cpp writes its log from a background thread and occasionally loses the
    last lines (the KL summary) at process exit, so a run whose summary is missing
    is repeated, up to ``retries`` times.
    """
    cmd = [
        perplexity_bin,
        "-m", model,
        "-f", text_file,
        "--kl-divergence-base", base_logits,
        "--kl-divergence",
        *(extra or []),
    ]
    log = ""
    for _attempt in range(max(1, retries)):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        log = proc.stdout + proc.stderr
        if proc.returncode != 0:
            raise RuntimeError(f"llama-perplexity failed ({proc.returncode}):\n{log[-2000:]}")
        res = parse_kld_output(log)
        if "kld_mean" in res and "top1_agreement_pct" in res:
            res["model"] = model
            res["text"] = text_file
            return res
    raise RuntimeError(f"llama-perplexity finished but its KL summary was missing after {retries} runs:\n{log[-1500:]}")
