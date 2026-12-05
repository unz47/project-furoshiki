"""Turn a recipe into llama-quantize arguments.

llama-quantize matches ``--tensor-type`` patterns with ``std::regex_search`` on
the (lower-cased) GGUF tensor name and the **first match wins**, so we emit one
anchored rule per tensor class and per layer. Tensors llama.cpp never
quantizes (``*_norm.weight``, ``ffn_gate_inp``, 1-D tensors) are left alone.

GGUF names for Ergo (llama.cpp src/models/ergo.cpp):
  token_embd, output,
  blk.N.attn_qkv, blk.N.attn_output,
  blk.0.ffn_up / ffn_down                    (dense block)
  blk.N.ffn_up_exps / ffn_down_exps          (routed experts, N >= 1)
  blk.N.ffn_up_shexp / ffn_down_shexp        (shared expert)
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass

from .recipe import Recipe

IQ_NEEDS_IMATRIX = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "Q2_K"}


@dataclass
class QuantArgs:
    rules: list[str]           # "pattern=type" lines for --tensor-type-file
    token_embd: str
    output: str
    warnings: list[str]

    def tensor_type_file(self) -> str:
        return "\n".join(self.rules) + "\n"

    def command(
        self,
        src: str,
        dst: str,
        types_file: str,
        imatrix: str | None,
        binary: str = "llama-quantize",
        base_type: str = "Q8_0",
        threads: int | None = None,
    ) -> str:
        parts = [binary]
        if imatrix:
            parts += ["--imatrix", imatrix]
        parts += [
            "--token-embedding-type", self.token_embd.lower(),
            "--output-tensor-type", self.output.lower(),
            "--tensor-type-file", types_file,
            src, dst, base_type,
        ]
        if threads:
            parts.append(str(threads))
        return " ".join(shlex.quote(p) for p in parts)


def _t(q: str) -> str:
    return q.lower()


def build_quant_args(recipe: Recipe, has_imatrix: bool = True) -> QuantArgs:
    arch = recipe.arch
    q = recipe.quant
    rules: list[str] = []
    warnings: list[str] = []

    if arch.name != "ergo-1.0":
        warnings.append(f"tensor names are written for Ergo; check them for {arch.name}")

    # per-layer routed experts first (most specific)
    for lp in recipe.layers:
        rules.append(rf"^blk\.{lp.layer}\.ffn_up_exps\.weight$={_t(lp.up)}")
        rules.append(rf"^blk\.{lp.layer}\.ffn_down_exps\.weight$={_t(lp.down)}")
    # shared experts, attention, dense block
    rules.append(rf"\.ffn_(up|down)_shexp\.weight$={_t(q['shared_expert'])}")
    rules.append(rf"\.attn_(qkv|output)\.weight$={_t(q['attn'])}")
    for l in arch.dense_layers:
        rules.append(rf"^blk\.{l}\.ffn_(up|down)\.weight$={_t(q['dense_ffn'])}")

    used = {lp.up.upper() for lp in recipe.layers} | {lp.down.upper() for lp in recipe.layers}
    used |= {q[k].upper() for k in ("attn", "shared_expert", "dense_ffn", "token_embd", "output")}
    need = sorted(used & IQ_NEEDS_IMATRIX)
    if need and not has_imatrix:
        warnings.append(f"{', '.join(need)} need an importance matrix (--imatrix); results without one are poor")
    if q["router"].upper() != "F32":
        warnings.append("llama.cpp never quantizes ffn_gate_inp; router type in the recipe is ignored")
    if len(set(recipe.experts_per_layer)) > 1:
        warnings.append("expert count varies by layer: prune with a per-layer-aware converter/loader first")
    elif recipe.experts_per_layer[0] != arch.n_experts:
        warnings.append(f"recipe keeps {recipe.experts_per_layer[0]} experts/layer: quantize the PRUNED GGUF, "
                        "not the original")
    return QuantArgs(rules=rules, token_embd=q["token_embd"], output=q["output"], warnings=warnings)
