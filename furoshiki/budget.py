"""Size, memory-fit and decode-speed estimates for a recipe.

Everything here is arithmetic on published architecture numbers, so it is
cheap to run before spending GPU hours. Speeds are memory-bandwidth upper
bounds, not predictions.
"""

from __future__ import annotations

from dataclasses import dataclass

from .quant_types import bpw, nbytes
from .recipe import NON_EXPERT_CLASSES, Recipe

GB = 1e9
GIB = 1024**3

KV_BYTES = {"f16": 2.0, "bf16": 2.0, "q8_0": 1.0625, "fp8": 1.0, "q4_0": 0.5625}


@dataclass
class Budget:
    recipe: Recipe
    by_class: dict[str, float]          # bytes per tensor class
    params_by_class: dict[str, float]   # params per tensor class
    expert_bpw: float                   # mean bpw across routed experts
    active_bytes_dense: float           # per token, non-routed weights
    active_bytes_experts: float         # per token, routed experts (top_k)

    @property
    def total_bytes(self) -> float:
        return sum(self.by_class.values())

    @property
    def total_params(self) -> float:
        return sum(self.params_by_class.values())

    @property
    def expert_bytes(self) -> float:
        return self.by_class["experts_up"] + self.by_class["experts_down"]

    @property
    def non_expert_bytes(self) -> float:
        return self.total_bytes - self.expert_bytes

    @property
    def active_bytes(self) -> float:
        return self.active_bytes_dense + self.active_bytes_experts


def estimate(recipe: Recipe) -> Budget:
    arch = recipe.arch
    params = arch.param_breakdown(recipe.experts_per_layer)

    by_class: dict[str, float] = {}
    for cls in NON_EXPERT_CLASSES:
        by_class[cls] = nbytes(params[cls], recipe.quant[cls])

    up_bytes = down_bytes = 0.0
    active_exp = 0.0
    for lp in recipe.layers:
        u = nbytes(arch.expert_up_params, lp.up)
        dn = nbytes(arch.expert_down_params, lp.down)
        up_bytes += u * lp.keep
        down_bytes += dn * lp.keep
        active_exp += arch.top_k * (u + dn)
    by_class["experts_up"] = up_bytes
    by_class["experts_down"] = down_bytes

    exp_params = params["experts_up"] + params["experts_down"]
    expert_bpw = (up_bytes + down_bytes) * 8 / exp_params if exp_params else 0.0

    active_dense = (
        by_class["output"]
        + by_class["attn"]
        + by_class["dense_ffn"]
        + by_class["shared_expert"]
        + by_class["router"]
        + by_class["norms"]
    )
    if recipe.total_experts:
        active_dense += by_class["expert_norm"] * arch.top_k * len(recipe.layers) / recipe.total_experts
    # embedding: one row per token
    active_dense += arch.hidden * bpw(recipe.quant["token_embd"]) / 8
    return Budget(recipe, by_class, params, expert_bpw, active_dense, active_exp)


@dataclass
class Fit:
    model_bytes: float
    kv_bytes: float
    overhead_bytes: float
    pool_bytes: float

    @property
    def need_bytes(self) -> float:
        return self.model_bytes + self.kv_bytes + self.overhead_bytes

    @property
    def headroom_bytes(self) -> float:
        return self.pool_bytes - self.need_bytes

    @property
    def fits(self) -> bool:
        return self.headroom_bytes >= 0


def memory_fit(
    b: Budget,
    ram_gb: float,
    vram_gb: float = 0.0,
    ctx: int = 131072,
    kv_type: str = "q8_0",
    os_reserve_gb: float = 8.0,
    compute_buffer_gb: float = 4.0,
) -> Fit:
    kv = b.recipe.arch.kv_bytes(ctx, KV_BYTES[kv_type.lower()])
    return Fit(
        model_bytes=b.total_bytes,
        kv_bytes=kv,
        overhead_bytes=(os_reserve_gb + compute_buffer_gb) * GB,
        pool_bytes=(ram_gb + vram_gb) * GB,
    )


def decode_bound(b: Budget, ram_bw_gbs: float, gpu_holds_dense: bool = False) -> float:
    """Upper bound on decode tokens/s when weights stream from system RAM.

    With ``gpu_holds_dense`` the attention/shared/output weights live on a GPU
    (assumed much faster), so only routed experts are read from RAM.
    """
    per_tok = b.active_bytes_experts if gpu_holds_dense else b.active_bytes
    return ram_bw_gbs * GB / per_tok


def format_report(
    b: Budget,
    fit: Fit | None = None,
    ram_bw_gbs: float | None = None,
) -> str:
    r = b.recipe
    lines = []
    lines.append(f"# {r.name}  ({r.arch.name})")
    keeps = r.experts_per_layer
    lines.append(
        f"routed experts kept: {r.total_experts:,} / {r.arch.n_experts * len(keeps):,} "
        f"(per layer min {min(keeps)}, mean {sum(keeps) / len(keeps):.1f}, max {max(keeps)})"
    )
    lines.append(f"total params: {b.total_params / 1e9:,.1f} B   mean expert bpw: {b.expert_bpw:.3f}")
    if len(set(keeps)) > 1:
        lines.append("note: expert count varies by layer -> needs a llama.cpp build with per-layer expert counts "
                     "(stock llama.cpp loads one n_expert for all layers; use `furoshiki plan --uniform` for stock)")
    lines.append("")
    lines.append(f"{'tensor class':<16}{'params (B)':>12}{'type':>10}{'size (GB)':>12}")
    for cls, by in b.by_class.items():
        qt = r.quant.get(cls, "mixed")
        lines.append(f"{cls:<16}{b.params_by_class[cls] / 1e9:>12.2f}{qt:>10}{by / GB:>12.2f}")
    lines.append(f"{'TOTAL':<16}{b.total_params / 1e9:>12.2f}{'':>10}{b.total_bytes / GB:>12.2f}")
    lines.append(f"  = {b.total_bytes / GIB:.2f} GiB  (experts {b.expert_bytes / GB:.1f} GB, rest {b.non_expert_bytes / GB:.1f} GB)")
    lines.append("")
    lines.append(
        f"read per decoded token: {b.active_bytes / GB:.2f} GB "
        f"(routed experts {b.active_bytes_experts / GB:.2f} GB + rest {b.active_bytes_dense / GB:.2f} GB)"
    )
    if ram_bw_gbs:
        lines.append(
            f"decode upper bound @ {ram_bw_gbs:g} GB/s: "
            f"{decode_bound(b, ram_bw_gbs):.1f} tok/s all-in-RAM, "
            f"{decode_bound(b, ram_bw_gbs, gpu_holds_dense=True):.1f} tok/s with non-expert weights on GPU"
        )
    if fit is not None:
        lines.append("")
        verdict = "FITS" if fit.fits else "DOES NOT FIT"
        lines.append(
            f"memory: model {fit.model_bytes / GB:.1f} + KV {fit.kv_bytes / GB:.1f} + overhead "
            f"{fit.overhead_bytes / GB:.1f} = {fit.need_bytes / GB:.1f} GB "
            f"vs pool {fit.pool_bytes / GB:.1f} GB -> {verdict} "
            f"(headroom {fit.headroom_bytes / GB:+.1f} GB)"
        )
        if not fit.fits:
            room = fit.pool_bytes - fit.kv_bytes - fit.overhead_bytes - b.non_expert_bytes
            frac = max(0.0, min(1.0, room / b.expert_bytes))
            lines.append(
                f"hot/cold option: keep {frac:.0%} of routed-expert bytes resident in memory, "
                f"stream the other {b.expert_bytes * (1 - frac) / GB:.1f} GB from NVMe (Strata-style)"
            )
    return "\n".join(lines)
