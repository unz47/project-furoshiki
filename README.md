# Project Furoshiki 風呂敷

**Language-aware compression for giant Mixture-of-Experts models.**
Wrap a trillion-parameter model small enough to carry home, without dropping the language you actually use.

[日本語 README](README.ja.md)

> Status: **v0.1.0, pre-alpha.** The full toolchain works end to end on a tiny random Ergo with real
> llama.cpp binaries (CI: `e2e`). No compressed Ergo weights have been released yet; every number below
> is an estimate unless it says "measured". Step-by-step guide (Japanese): [docs/RUNBOOK.ja.md](docs/RUNBOOK.ja.md).

## Why

Community compressions of huge MoE models (Ergo, DeepSeek, GLM …) choose which experts to prune and
how to quantize using mostly English calibration data. That works for English and quietly breaks other
languages: one public Ergo prune calibrated with zero multilingual documents reports a mean KL of
**2.91** and **42%** top-1 agreement on non-English text, against 0.39 / 81% on the rest.

Furoshiki makes the target language a first-class input:

* routing statistics are collected **per domain** (`ja`, `code`, `en`, …), not pooled;
* pruning plans **protect each domain's most salient experts** in every layer, so Japanese cannot be outvoted;
* quality gates measure KL and top-1 agreement **per domain** against the original model.

The first target is **Amazon Ergo 1.0** (1.1T total / 55B active, 63 MoE layers × 256 experts) for Japanese,
on a machine with **~200 GB of RAM**.

## Planned tiers for Ergo (estimates)

| Tier | Experts kept | File | Target machine | Decode bound @ 90 GB/s* |
|---|---|---|---|---|
| `furoshiki-ja-s` | 9,000 / 16,128 | 183 GB | 200 GB RAM, no GPU, 64K ctx | 3.3 tok/s (10 with a GPU for non-expert weights) |
| `furoshiki-ja-m` | 10,600 / 16,128 | 211 GB | 200 GB RAM + 32 GB VRAM, 128K ctx | ~10 tok/s |
| `furoshiki-ja-hc` | all 16,128 | 339 GB on NVMe | 200 GB RAM keeps ~51% of expert bytes hot | depends on cache hit rate |
| `furoshiki-ja-s-uniform` | 142 × 63 = 8,946 | 180 GB | as S, loads in **stock llama.cpp** | as S |
| `furoshiki-ja-m-uniform` | 168 × 63 = 10,584 | 210 GB | as M, loads in **stock llama.cpp** | as M |

S and M protect the first/last layers and keep a different number of experts per layer, which needs a loader
with per-layer expert counts; the `-uniform` tiers work with llama.cpp today.

\* Memory-bandwidth upper bound from `furoshiki budget`, not a benchmark. One finding from the size model:
about **18 GB of the ~27 GB read per token is non-expert weight** (attention, shared experts, the 262K-vocab
output head). On a RAM-bound box, putting those on even a modest GPU matters more than another bit of expert precision.

Architecture details are verified against the transformers and llama.cpp Ergo implementations; the size model
reproduces the published BF16 and MXFP4 checkpoints within 0.05%. See `tests/test_budget.py` and `docs/design.md`.

## Quick start

```bash
pip install -e ".[dev]"

# where do the bytes go?
furoshiki arch ergo-1.0

# does a recipe fit my machine, and how fast could it possibly decode?
furoshiki budget recipes/ergo/furoshiki-ja-s.yaml --ram 200 --ctx 65536 --bandwidth 90

# Phase 0: how good is the ORIGINAL Ergo at Japanese? (Bedrock, OpenAI-compatible endpoint)
export AWS_BEARER_TOKEN_BEDROCK=...
furoshiki smoke --profile bedrock-ergo --out runs/bedrock/smoke.json

# later: the same checks against a compressed GGUF behind llama-server
furoshiki smoke --profile local-llamacpp --out runs/s-v0/smoke.json
furoshiki compare runs/bedrock/smoke.json runs/s-v0/smoke.json

# fidelity to the original, per domain (wraps llama-perplexity --kl-divergence)
furoshiki kld --model furoshiki-ja-s.gguf --text eval-ja.txt --base-logits base-ja.kld
```

The compression pipeline (details in the runbook):

```bash
tools/route-dump/build.sh /path/to/llama.cpp                       # builds furoshiki-route-dump + llama tools
furoshiki-route-dump -m ergo.gguf --domain ja=calib-ja.txt --domain code=calib-code.txt \
    --domain en=calib-en.txt --with-norms --out routes.frst         # per-domain routing statistics
furoshiki stats-import routes.frst --out stats.npz                  # + cross-domain overlap summary
furoshiki plan stats.npz --total 8946 --uniform --criterion mass --out plan.json
furoshiki prune-gguf ergo-bf16.gguf pruned.gguf --plan plan.json    # bit-exact expert removal
furoshiki quant-args recipes/ergo/furoshiki-ja-s-uniform.yaml --src pruned.gguf --dst out.gguf \
    --imatrix imatrix-ja.gguf | sh                                  # per-tensor types from the recipe
```

## How it works

```
calib mix (ja / code / en) ──► routing profiler ──► per-domain REAP stats (.npz)
                                                         │
                                                         ▼
                         recipe.yaml ◄── pruning planner (protect domains, protect end layers,
                              │                            entropy-based per-layer budgets)
                              ▼
                     budget check (size, RAM fit, decode bound)
                              │
                              ▼
            prune + ja-imatrix quantize ──► GGUF ──► eval: KL / top-1 per domain,
                                                     JA smoke set, JMMLU, code, tool calls
```

| Path | What |
|---|---|
| `furoshiki/archs/` | Architecture specs (Ergo 1.0) |
| `furoshiki/budget.py` | Size / memory-fit / decode-bound estimates |
| `furoshiki/recipe.py` | Recipe format (per-tensor-class quant, per-layer expert counts) |
| `furoshiki/profiler/` | Per-domain routing statistics, `.frst` import, Ergo router reference, pruning planner |
| `tools/route-dump/` | `furoshiki-route-dump`: llama.cpp tool recording routing per domain (any MoE arch) |
| `furoshiki/surgery.py`, `surgery_gguf.py` | Expert removal for safetensors (per-layer counts) and GGUF (uniform) |
| `furoshiki/quantize.py` | Recipe → llama-quantize `--tensor-type-file` |
| `furoshiki/calib/` | Domain-tagged calibration + held-out eval text builder |
| `furoshiki/eval/` | OpenAI-compatible client (Bedrock & local), JA smoke set, MCQ runner, KL wrapper |
| `recipes/ergo/` | Reference recipes (validated sizes) and Furoshiki draft tiers |

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md). In short: **Phase 0** baseline Japanese quality of the original →
**Phase 1** where Japanese routes (the first real finding) → **Phase 2** unpruned JA-imatrix quant →
**Phase 3** JA-aware prune to 200 GB → **Phase 4** hot/cold runtime and upstream contributions.

## Prior art and credits

* **REAP** expert pruning (Lasby et al., 2025) — the saliency criterion used here.
* **llama.cpp** — GGUF, imatrix quantization, `llama-perplexity` KL measurement, MoE expert cache.
* **Strata** and **Project Maya** — the hot-expert residency idea and fidelity-first reporting
  (top-1 agreement with the original) that this project borrows.
* **ergo-compact-lab / Ergo-1.0-Compact-GGUF**, **Nota AI**'s non-uniform Ergo prune, and the
  **Ergo GF2 EXL3** project, whose published failure analysis motivated this one.

## License

Code: MIT (see `LICENSE`). Model derivatives are governed by the original model's license —
for Ergo, the **Amazon Ergo Open-Weights License** and its Acceptable Use Policy, which must ship
with any redistributed weights. Benchmark and calibration data are not redistributed.
