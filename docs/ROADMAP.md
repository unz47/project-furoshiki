# Roadmap

**Goal (since v0.2): Ergo as a coding agent, as small as it can be while passing the agent gate.**

## Agent track (v0.2)
- [x] Agent eval: tool loop (list/read/write/str_replace/run_tests/finish), 12 held-out Japanese-instruction
      repos validated to fail-then-pass, failure-mode counters, transcripts
- [x] Agent calibration: original model synthesizes + validates tasks, solves them; transcripts rendered with
      the GGUF chat template; whole-transcript holdout for KL
- [x] `fit` / `--ladder`: size budget → recipe, 200 → 55 GB ladder
- [ ] Baseline the original on Bedrock (`agent --repeats 3`) and fix the gate thresholds
- [ ] Collect ~300 validated tasks and their transcripts
- [ ] Route-dump with `agent` domain; compare `--criterion reap` vs `mass` on one rung
- [ ] Binary-search the ladder; publish the smallest passing rung with its agent/KL table

Each phase ships something useful on its own, so the project is worth following
even before a 200 GB model exists.

## Phase 0 — Baseline: is the original any good at Japanese?  *(cost: API only)*
- [x] OpenAI-compatible client, one code path for Bedrock and local servers
- [x] Japanese smoke set v0.1 (22 original items: keigo, readings, JP knowledge, math, code, tool-call JSON, translation)
- [x] MCQ runner (JMMLU-style JSONL)
- [ ] Run smoke + JMMLU subset + Japanese MT-Bench against `global.amazon.ergo-1.0`
- [ ] Publish `reports/ergo-1.0-ja-baseline.md`
- **Go / no-go:** if the original is weak at Japanese, compression is not the bottleneck; say so and stop or switch base model.

## Phase 1 — Where does Japanese route?  *(cost: a few hours of rented GPUs)*
- [x] Per-domain routing statistics + REAP saliency (`profiler/stats.py`)
- [x] Architecture verified against transformers + llama.cpp Ergo implementations (size model within 0.05%)
- [x] Ergo router reference (`profiler/routing.py`), matches `ErgoTopkRouter`
- [x] `furoshiki-route-dump`: per-domain routing stats from llama.cpp graph callbacks (any MoE arch);
      verified to 1e-7 on a tiny Ergo, incl. per-expert output norms
- [x] `stats-import` with cross-domain routing overlap summary
- [x] Calibration / held-out eval text builder with ja / code / en mix
- [ ] Run route-dump on the real model (big-RAM CPU box or GPU node) with calib-v1
- [ ] Report: per-layer overlap of ja vs en vs code expert sets, routing entropy by layer, "Japanese-only" experts
- [ ] Reference logits for KL (`llama-perplexity --kl-divergence-base`) on eval-ja / eval-code / eval-en

## Phase 2 — Unpruned JA-imatrix quant  *(first downloadable artifact)*
- [x] `quant-args`: recipe → llama-quantize `--tensor-type-file` (first-match regex semantics, verified end-to-end)
- [ ] `llama-imatrix` on `calib-all.txt` (ja-weighted)
- [ ] ~2.3–2.5 bpw experts, Q8 attention/embeddings, Q4_K shared → ~300–340 GB
- [ ] Compare KL per domain vs an English-imatrix quant of the same size (the core claim of the project)

## Phase 3 — JA-aware prune to 200 GB  *(the headline)*
- [x] Pruning planner: domain-weighted saliency, per-domain protection, protected end layers, entropy allocation
- [x] Size / RAM-fit / decode-bound checks for recipes
- [x] Checkpoint surgery: `prune` (safetensors, per-layer counts, MXFP4/BF16/FP32 exact) and
      `prune-gguf` (uniform counts, stock llama.cpp); e2e-verified to reproduce logits exactly
- [x] Uniform tiers (`furoshiki-ja-s-uniform` 180 GB, `-m-uniform` 210 GB) for stock llama.cpp
- [ ] Per-layer expert counts in llama.cpp (upstream PR) for the non-uniform tiers
- [ ] Gates: abort if eval-ja KL or top-1 agreement crosses thresholds at a checkpoint layer
- [ ] Release `furoshiki-ja-s` / `-m` with full per-domain fidelity tables
- [ ] Optional healing: router-only or LoRA distillation on Japanese, teacher = original

## Phase 4 — Runtime
- [ ] Hot/cold placement: pick the resident expert set from Phase 1 frequencies (`furoshiki-ja-hc`)
- [ ] Measure tok/s on real 192–256 GB desktops; report against the bandwidth bound
- [ ] Upstream what generalizes (llama.cpp, Strata/Maya-style forks)

## Later
- Other base models (DeepSeek, GLM, Kimi) via new `archs/*.yaml`
- Other languages: the pipeline is language-agnostic; Japanese is the first instance
