# Design notes

## Ergo 1.0 parameter model

From the published config: 64 layers (layer 0 dense, 1–63 MoE), hidden 8192, vocab 262,144
(untied in/out embeddings), 64 query / 8 KV heads × 128, global attention every 4th layer with a
512-token window elsewhere, 256 routed experts (top-8, sigmoid routing) with intermediate 4096, a
shared expert of 8192, and a dense first block of 32768.

Verified on 2026-12-05 against `transformers/models/ergo` and llama.cpp `src/models/ergo.cpp`:

* Experts, the shared expert and the dense block are **up/down + relu²**, no gate projection.
* Every routed expert's output goes through **its own RMSNorm** (`post_expert_norm`, weight
  `[n_experts, hidden]`) before the router weight is applied; the shared expert has one too.
* Router: sigmoid scores, `e_score_correction_bias` added for selection only, weights renormalised
  over the top-8 and scaled by √8.
* Global (NoPE) layers are those with `(i + 1) % 4 == 0`; the rest use a 512-token window + RoPE.
* `embed_tokens`, the router and all norms are kept in FP32 in the released checkpoints.

With those details the size model reproduces the published BF16 (2,215.67 GB) and MXFP4 (626 GB)
checkpoints to within 0.05%.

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

### Ergo-specific: the per-expert output norm flattens REAP

REAP multiplies the gate by `||f_j(x)||`. In Ergo `f_j(x)` is RMS-normalised and scaled by a fixed
per-expert weight vector, so `||f_j(x)|| ≈ const_j` for every token: REAP collapses to
"mean gate × a per-expert constant" and stops reflecting how often an expert works. Furoshiki
therefore also offers `--criterion mass` = REAP mean × routing frequency (expected contribution
per token). `furoshiki-route-dump --with-norms` records the true `||w·f_j(x)||`, so both criteria
can be compared on real data; the e2e test checks the recorded norms against the analytic value
`(1 + j/8)·√hidden` on a tiny model to 1e-7.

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

## Two pruning paths

| | GGUF (`prune-gguf`) | safetensors (`prune`) |
|---|---|---|
| expert count | same in every layer (`plan --uniform`) | per layer |
| loads in | stock llama.cpp today | loaders that read `config.json["furoshiki"]` |
| input | any GGUF incl. MXFP4/quantized | original MXFP4/BF16 or HF-format checkpoint |
| exactness | per-expert blocks copied bit-exact | same |

llama.cpp stores one `expert_count` per model (`hparams.n_expert`), so a model whose layers keep
different numbers of experts needs loader support first. The uniform tiers trade the end-layer
protection for loading everywhere; measure both with `furoshiki kld` before choosing.

## Verification

`tests/test_e2e_llamacpp.py` (CI: `.github/workflows/e2e.yml`) builds a tiny random Ergo GGUF with
8 of 16 experts made unreachable through the selection bias, then runs the whole pipeline with real
llama.cpp binaries: route-dump → stats → plan (from statistics alone) → prune-gguf → KL against the
original → imatrix → recipe quantization. It asserts that the planner keeps exactly the reachable
experts, that the pruned model reproduces the original logits (KL < 1e-5, top-1 agreement 100%),
and that every tensor ends up with the type the recipe asked for.

## Goal: the smallest model that still works as a coding agent

No size is fixed. `furoshiki fit` maps a size budget to a recipe by compressing in a fixed order that
puts the best-evidenced, cheapest losses first (REAP-style pruning to 50% before sub-2-bit quantization),
and `--ladder` emits a series of budgets. Each rung is built (plan → prune-gguf → imatrix → quantize),
pre-filtered by KL on held-out agent transcripts, and then judged by the agent gate. Binary search over
the ladder finds the boundary in about log2(rungs) builds.

### Why an agentic gate

Agent use compounds small per-token errors over dozens of steps, and the first thing to break under
heavy compression is often the tool-call format, not the answer. `furoshiki agent` therefore scores
by the repository's tests after the episode (not by what the model claims) and reports malformed
tool calls, unknown tools and replies without a tool call separately, so a failing rung says *how*
it fails. The 12 built-in tasks are validated by the test suite to fail as shipped and pass with the
reference fix; they are a held-out gate and never used for calibration.

### Why the original model's own transcripts as calibration

Pruning keeps experts that the calibration traffic uses. The closest match to deployment traffic is
the original model doing the job: `agent-tasks-gen` has it write small repos with tests and a fix
(kept only if tests fail before and pass after), `agent --traces` has it solve them, and
`render-traces` passes the transcripts through the chat template stored in the GGUF so the routing
statistics see the exact token stream used at inference (tool schemas, tool-call syntax, roles).
Whole transcripts are held out for the KL pre-filter.
