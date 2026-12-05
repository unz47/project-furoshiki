# Design notes

## Ergo 1.0 parameter model

From the published config: 64 layers (layer 0 dense, 1–63 MoE), hidden 8192, vocab 262,144
(untied in/out embeddings), 64 query / 8 KV heads × 128, global attention every 4th layer with a
512-token window elsewhere, 256 routed experts (top-8, sigmoid routing) with intermediate 4096, a
shared expert of 8192, and a dense first block of 32768.

Two fields are **inferred**, not stated: routed/shared experts and the dense block are modelled
as up+down projections without a gate. With gated (3-matrix) experts the total would be ~1.65T,
which contradicts the published 1.1T; with 2-matrix experts we get 1,105B total / 54.8B active
and reproduce the BF16 (2,216 GB), MXFP4 (626 GB) and a third-party GGUF (207 GB) to within 1%.
Third-party GGUF cards also only mention `up`/`down` expert tensors. Confirm against the official
modeling code before checkpoint surgery.

| class | params | share |
|---|---|---|
| routed experts | 1,082 B | 97.9% |
| attention | 9.7 B | 0.9% |
| shared experts | 8.5 B | 0.8% |
| embeddings + output | 4.3 B | 0.4% |
| dense block, routers, norms | 0.7 B | <0.1% |

## Why per-domain statistics

REAP ranks expert *j* by the mean of `gate_j(x) · ||f_j(x)||` over the tokens routed to it. Pooled
over an English-heavy calibration set, an expert that matters only for Japanese is either never
seen (score 0) or seen rarely. The planner therefore:

1. computes saliency per domain and normalises it within each layer;
2. mixes domains with explicit weights (default ja 0.5 / code 0.3 / en 0.2);
3. force-keeps each weighted domain's top `protect_top_frac` experts per layer;
4. shrinks REAP means with a pseudo-count prior, so an expert seen three times with a big gate
   does not outrank a workhorse (found while testing the planner on synthetic routing).

`tests/test_planner.py::test_english_only_calibration_drops_japanese` reproduces the failure mode
on synthetic data; the neighbouring tests show the fixes.

## Memory and speed arithmetic

Decode reads, per token, the non-expert weights plus `top_k` experts per MoE layer. For the draft
2-bit tiers that is ~27 GB/token, of which ~18 GB is non-expert (Q8 attention 10.3 GB, Q4_K shared
4.8 GB, Q8 output head 2.3 GB). On dual-channel DDR5 (~90 GB/s) the all-in-RAM bound is ~3.3 tok/s;
moving non-expert weights to a GPU lifts the bound to ~10 tok/s. Lowering expert bits barely moves
these numbers; placement does.

KV cache is small: only the 16 global layers grow with context (64 KiB/token at FP16, 32 GiB at 1M
tokens in FP8, matching the SGLang note); local layers are capped by the 512-token window.
