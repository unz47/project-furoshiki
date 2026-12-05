# Project Furoshiki 風呂敷

**Use-aware compression for giant Mixture-of-Experts models.**
Wrap a trillion-parameter model small enough to carry home, keeping only what your workload actually uses.

The first target: **Amazon Ergo 1.0 as a coding agent (with Japanese instructions), as small as it can be
while still passing an agentic coding gate.** No size is fixed in advance; the project searches for the
smallest model that still works.

[日本語 README](README.ja.md)

> Status: **v0.2.0, pre-alpha.** The full toolchain works end to end on a tiny random Ergo with real
> llama.cpp binaries (CI: `e2e`). No compressed Ergo weights have been released yet; every number below
> is an estimate unless it says "measured". Step-by-step guide (Japanese): [docs/RUNBOOK.ja.md](docs/RUNBOOK.ja.md).

## Why

Community compressions of huge MoE models (Ergo, DeepSeek, GLM …) choose which experts to prune and
how to quantize using mostly English calibration data. That works for English and quietly breaks other
languages: one public Ergo prune calibrated with zero multilingual documents reports a mean KL of
**2.91** and **42%** top-1 agreement on non-English text, against 0.39 / 81% on the rest.

The same happens with domains: REAP's authors report near-lossless code generation after pruning half the
experts of Qwen3-Coder-480B and Kimi-K2, yet a Qwen3-30B-A3B calibrated on generic web text (C4) scores 0
on their coding benchmarks at 50% pruning. **What you calibrate on decides what survives.**

Furoshiki makes the workload a first-class input:

* calibration data is **the original model's own agent transcripts** (tool calls, diffs, test logs,
  Japanese instructions), rendered through its own chat template;
* routing statistics are collected **per domain** (`agent`, `ja`, `code`, `en`), not pooled, and pruning
  plans protect each domain's most salient experts in every layer;
* the quality gate is **agentic**: can the compressed model fix small repos with tools until the tests pass,
  without malformed tool calls? KL against the original is only the cheap pre-filter.

## Size ladder for Ergo (estimates)

`furoshiki fit --ladder ...` turns size budgets into recipes, compressing in a fixed order (prune experts to 50% →
1.75-bit up projections → trim non-expert weights → 1.75-bit everywhere → 1.5-bit). The smallest rung that passes
the agent gate is the release; a binary search needs about four builds.

| rung | experts / layer | est. size | policy |
|---|---|---|---|
| `agent-200gb` | 159 | 200 GB | P0 prune, ~2-bit experts |
| `agent-150gb` | 122 | 149 GB | P1 + 1.75-bit up |
| `agent-113gb` | 90 | 112 GB | P2 + trimmed attention/shared |
| `agent-090gb` | 76 | 89 GB | P3 1.75-bit experts |
| `agent-064gb` | 53 | 63 GB | P4 extreme (expect failures) |

Full ladder: `recipes/ergo/ladder/`. All rungs keep the same expert count in every layer, so they load in stock llama.cpp.

### Earlier fixed tiers (estimates)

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

# Phase 0: how good is the ORIGINAL Ergo as a coding agent? (Bedrock, OpenAI-compatible endpoint)
read -s AWS_BEARER_TOKEN_BEDROCK && export AWS_BEARER_TOKEN_BEDROCK
furoshiki agent --profile bedrock-ergo --repeats 3 --out runs/bedrock/agent.json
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
furoshiki plan stats.npz --total 5670 --uniform --criterion mass --min-keep 8 --out plan.json   # 90 x 63
furoshiki prune-gguf ergo-bf16.gguf pruned.gguf --plan plan.json    # bit-exact expert removal
furoshiki quant-args recipes/ergo/ladder/agent-113gb.yaml --src pruned.gguf --dst out.gguf \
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
| `furoshiki/eval/` | OpenAI-compatible client (Bedrock & local), **agent eval** (12 held-out repos, tool loop), JA smoke set, MCQ, KL wrapper |
| `furoshiki/calib/agent_traces.py` | Original model writes + validates tasks, solves them; transcripts → chat-template calibration text |
| `furoshiki/fit.py` | Size budget → recipe; size ladder |
| `recipes/ergo/` | Reference recipes (validated sizes) and Furoshiki draft tiers |

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md) and the step-by-step [runbook](docs/RUNBOOK.ja.md): baseline the original
as an agent → collect its own agent transcripts → routing statistics → binary-search the size ladder against the
agent gate → release the smallest passing rung.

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
