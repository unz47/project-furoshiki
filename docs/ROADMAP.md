# Roadmap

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
- [x] Ergo-style router reference (`profiler/routing.py`) — **verify against official modeling code**
- [x] Calibration / held-out eval text builder with ja / code / en mix
- [ ] Layer-streaming executor: run calibration through Ergo one layer at a time from safetensors on a single GPU
      (or hook vLLM/SGLang on a rented 8×H200 node), feeding `RoutingStats`
- [ ] Report: per-layer overlap of ja vs en vs code expert sets, routing entropy by layer, "Japanese-only" experts
- [ ] Reference logits for KL (`llama-perplexity --kl-divergence-base`) on eval-ja / eval-code / eval-en

## Phase 2 — Unpruned JA-imatrix quant  *(first downloadable artifact)*
- [ ] `llama-imatrix` on `calib-all.txt` (ja-weighted)
- [ ] ~2.3–2.5 bpw experts, Q8 attention/embeddings, Q4_K shared → ~300–340 GB
- [ ] Compare KL per domain vs an English-imatrix quant of the same size (the core claim of the project)

## Phase 3 — JA-aware prune to 200 GB  *(the headline)*
- [x] Pruning planner: domain-weighted saliency, per-domain protection, protected end layers, entropy allocation
- [x] Size / RAM-fit / decode-bound checks for recipes
- [ ] Checkpoint surgery (drop experts, remap router rows) + GGUF export; needs llama.cpp per-layer expert counts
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
