"""Architecture specs and per-tensor-class parameter counts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ARCH_DIR = Path(__file__).parent / "archs"


@dataclass
class Arch:
    name: str
    n_layers: int
    dense_layers: list[int]
    hidden: int
    vocab: int
    tied_embeddings: bool
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    global_every: int
    local_window: int
    dense_intermediate: int
    dense_gated: bool
    n_experts: int
    top_k: int
    expert_intermediate: int
    expert_gated: bool
    shared_intermediate: int
    shared_gated: bool
    hf_repo: str = ""
    expert_output_norm: bool = False
    routed_scaling_factor: float = 1.0
    extra: dict = field(default_factory=dict)

    # ---- layer bookkeeping -------------------------------------------------
    @property
    def moe_layers(self) -> list[int]:
        return [i for i in range(self.n_layers) if i not in self.dense_layers]

    @property
    def global_layers(self) -> list[int]:
        if self.global_every <= 0:
            return list(range(self.n_layers))
        return [i for i in range(self.n_layers) if (i + 1) % self.global_every == 0]

    @property
    def n_global_layers(self) -> int:
        return len(self.global_layers)

    @property
    def n_local_layers(self) -> int:
        return self.n_layers - self.n_global_layers

    # ---- parameter counts --------------------------------------------------
    @property
    def attn_params_per_layer(self) -> int:
        h, d = self.hidden, self.head_dim
        q = h * self.n_q_heads * d
        kv = 2 * h * self.n_kv_heads * d
        o = self.n_q_heads * d * h
        return q + kv + o

    @property
    def expert_up_params(self) -> int:
        mats = 2 if self.expert_gated else 1  # gate+up or up only
        return mats * self.hidden * self.expert_intermediate

    @property
    def expert_down_params(self) -> int:
        return self.expert_intermediate * self.hidden

    @property
    def expert_params(self) -> int:
        return self.expert_up_params + self.expert_down_params

    @property
    def shared_params_per_layer(self) -> int:
        mats = 3 if self.shared_gated else 2
        return mats * self.hidden * self.shared_intermediate

    @property
    def dense_ffn_params_per_layer(self) -> int:
        mats = 3 if self.dense_gated else 2
        return mats * self.hidden * self.dense_intermediate

    @property
    def router_params_per_layer(self) -> int:
        return self.hidden * self.n_experts + self.n_experts  # weight + selection bias

    @property
    def norm_params_per_layer(self) -> int:
        # 4 block norms + 2 residual gates + q/k norms (+ shared-expert norm on MoE layers, added below)
        return 6 * self.hidden + 2 * self.head_dim

    def param_breakdown(self, experts_per_layer: list[int] | None = None) -> dict[str, float]:
        """Parameter count by tensor class.

        ``experts_per_layer`` gives the kept routed experts for each MoE layer
        (same order as :pyattr:`moe_layers`); default keeps all.
        """
        n_moe = len(self.moe_layers)
        if experts_per_layer is None:
            experts_per_layer = [self.n_experts] * n_moe
        if len(experts_per_layer) != n_moe:
            raise ValueError(f"need {n_moe} expert counts, got {len(experts_per_layer)}")
        total_experts = sum(experts_per_layer)
        emb = self.vocab * self.hidden
        return {
            "token_embd": emb,
            "output": 0 if self.tied_embeddings else emb,
            "attn": self.attn_params_per_layer * self.n_layers,
            "dense_ffn": self.dense_ffn_params_per_layer * len(self.dense_layers),
            "shared_expert": self.shared_params_per_layer * n_moe,
            "experts_up": self.expert_up_params * total_experts,
            "experts_down": self.expert_down_params * total_experts,
            "router": self.router_params_per_layer * n_moe,
            "expert_norm": (self.hidden * total_experts) if self.expert_output_norm else 0,
            "norms": self.norm_params_per_layer * self.n_layers + self.hidden * n_moe + self.hidden,
        }

    def total_params(self, experts_per_layer: list[int] | None = None) -> float:
        return sum(self.param_breakdown(experts_per_layer).values())

    def active_params(self) -> float:
        """Parameters touched per decoded token (embedding row lookup excluded)."""
        b = self.param_breakdown()
        n_moe = len(self.moe_layers)
        return (
            b["output"]
            + b["attn"]
            + b["dense_ffn"]
            + b["shared_expert"]
            + b["router"]
            + self.top_k * self.expert_params * n_moe
        )

    # ---- KV cache ------------------------------------------------------------
    def kv_bytes(self, ctx: int, bytes_per_elem: float = 2.0) -> float:
        """KV cache bytes for one sequence of length ``ctx``.

        Global layers cache the full context; local (sliding-window) layers
        cache at most ``local_window`` tokens.
        """
        per_tok_layer = 2 * self.n_kv_heads * self.head_dim * bytes_per_elem
        glob = self.n_global_layers * ctx * per_tok_layer
        loc = self.n_local_layers * min(ctx, self.local_window) * per_tok_layer
        return glob + loc


def load_arch(name_or_path: str) -> Arch:
    p = Path(name_or_path)
    if not p.exists():
        p = ARCH_DIR / f"{name_or_path}.yaml"
    if not p.exists():
        available = ", ".join(x.stem for x in ARCH_DIR.glob("*.yaml"))
        raise FileNotFoundError(f"arch {name_or_path!r} not found (available: {available})")
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    a, f, m = d["attention"], d["dense_ffn"], d["moe"]
    return Arch(
        name=d["name"],
        hf_repo=d.get("hf_repo", ""),
        n_layers=d["n_layers"],
        dense_layers=list(d.get("dense_layers", [])),
        hidden=d["hidden"],
        vocab=d["vocab"],
        tied_embeddings=d.get("tied_embeddings", False),
        n_q_heads=a["n_q_heads"],
        n_kv_heads=a["n_kv_heads"],
        head_dim=a["head_dim"],
        global_every=a.get("global_every", 1),
        local_window=a.get("local_window", 0),
        dense_intermediate=f["intermediate"],
        dense_gated=f.get("gated", True),
        n_experts=m["n_experts"],
        top_k=m["top_k"],
        expert_intermediate=m["expert_intermediate"],
        expert_gated=m.get("expert_gated", True),
        shared_intermediate=m.get("shared_intermediate", 0),
        shared_gated=m.get("shared_gated", True),
        expert_output_norm=m.get("expert_output_norm", False),
        routed_scaling_factor=float(m.get("routed_scaling_factor", 1.0)),
        extra={k: v for k, v in m.items() if k == "routing"},
    )
