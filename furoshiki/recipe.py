"""Compression recipes: which experts to keep and how to store each tensor class.

A recipe is a YAML file. Minimal example::

    name: my-recipe
    arch: ergo-1.0
    quant:
      token_embd: Q8_0
      output: Q8_0
      attn: Q8_0
      dense_ffn: Q8_0
      shared_expert: Q4_K
      router: F32
      norms: F32
    experts:
      keep:
        default: 256            # experts kept per MoE layer
        total: 10552            # optional: spread this many evenly over non-overridden layers
        overrides:
          - {layers: "1-2,62-63", keep: 256}
        plan: plans/ja.json     # optional: per-layer counts from the pruning planner
      quant:
        up: IQ2_XXS
        down: IQ2_XXS
        overrides:
          - {layers: "1-4,61-63", down: Q2_K}

Layer numbers are absolute transformer layer indices (Ergo's MoE layers are 1..63).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .arch import Arch, load_arch

NON_EXPERT_CLASSES = (
    "token_embd",
    "output",
    "attn",
    "dense_ffn",
    "shared_expert",
    "router",
    "expert_norm",
    "norms",
)

DEFAULT_QUANT = {
    "token_embd": "Q8_0",
    "output": "Q8_0",
    "attn": "Q8_0",
    "dense_ffn": "Q8_0",
    "shared_expert": "Q8_0",
    "router": "F32",
    "expert_norm": "F32",
    "norms": "F32",
}


def parse_layers(spec: str | int | list) -> set[int]:
    """Parse "1-4,61-63" / 7 / [1, 2] into a set of layer indices."""
    if isinstance(spec, int):
        return {spec}
    if isinstance(spec, list):
        out: set[int] = set()
        for s in spec:
            out |= parse_layers(s)
        return out
    out = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out |= set(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


@dataclass
class LayerPlan:
    layer: int
    keep: int
    up: str
    down: str


@dataclass
class Recipe:
    name: str
    arch: Arch
    quant: dict[str, str]
    layers: list[LayerPlan]
    notes: str = ""
    source: Path | None = None
    meta: dict = field(default_factory=dict)

    @property
    def experts_per_layer(self) -> list[int]:
        return [lp.keep for lp in self.layers]

    @property
    def total_experts(self) -> int:
        return sum(self.experts_per_layer)


def _expert_counts(arch: Arch, keep_cfg: dict, base_dir: Path) -> dict[int, int]:
    moe = arch.moe_layers
    default = int(keep_cfg.get("default", arch.n_experts))
    counts = {l: default for l in moe}

    plan_path = keep_cfg.get("plan")
    if plan_path:
        p = Path(plan_path)
        if not p.is_absolute():
            p = base_dir / p
        plan = json.loads(p.read_text(encoding="utf-8"))
        for k, v in plan["counts"].items():
            counts[int(k)] = int(v)

    fixed: set[int] = set()
    for ov in keep_cfg.get("overrides", []) or []:
        for l in parse_layers(ov["layers"]):
            if l in counts:
                counts[l] = int(ov["keep"])
                fixed.add(l)

    total = keep_cfg.get("total")
    if total is not None and not plan_path:
        free = [l for l in moe if l not in fixed]
        remaining = int(total) - sum(counts[l] for l in fixed)
        if remaining < 0 or not free:
            raise ValueError("experts.keep.total is smaller than the fixed overrides")
        base, extra = divmod(remaining, len(free))
        for i, l in enumerate(free):
            counts[l] = base + (1 if i < extra else 0)

    for l, c in counts.items():
        if not 1 <= c <= arch.n_experts:
            raise ValueError(f"layer {l}: keep={c} outside 1..{arch.n_experts}")
        if c < arch.top_k:
            raise ValueError(f"layer {l}: keep={c} is below top_k={arch.top_k}")
    return counts


def load_recipe(path: str | Path) -> Recipe:
    path = Path(path)
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    arch_ref = d["arch"]
    if (path.parent / arch_ref).is_file():
        arch_ref = str(path.parent / arch_ref)
    arch = load_arch(arch_ref)
    quant = dict(DEFAULT_QUANT)
    quant.update({k: v for k, v in (d.get("quant") or {}).items()})
    unknown = set(quant) - set(NON_EXPERT_CLASSES)
    if unknown:
        raise ValueError(f"unknown tensor classes in quant: {sorted(unknown)}")

    ex = d.get("experts") or {}
    counts = _expert_counts(arch, ex.get("keep") or {}, path.parent)

    eq = ex.get("quant") or {}
    up_default = eq.get("up", "Q4_K")
    down_default = eq.get("down", up_default)
    ups = {l: up_default for l in arch.moe_layers}
    downs = {l: down_default for l in arch.moe_layers}
    for ov in eq.get("overrides", []) or []:
        for l in parse_layers(ov["layers"]):
            if l in ups:
                if "up" in ov:
                    ups[l] = ov["up"]
                if "down" in ov:
                    downs[l] = ov["down"]

    layers = [LayerPlan(l, counts[l], ups[l], downs[l]) for l in arch.moe_layers]
    return Recipe(
        name=d.get("name", path.stem),
        arch=arch,
        quant=quant,
        layers=layers,
        notes=d.get("notes", ""),
        source=path,
        meta=d.get("meta", {}) or {},
    )
