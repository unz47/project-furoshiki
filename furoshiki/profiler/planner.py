"""Turn routing statistics into a per-layer expert pruning plan.

The plan protects Japanese explicitly:

1. Per-domain saliency (REAP, or "mass" = REAP x frequency) is normalised within each layer, then mixed with
   ``domain_weights`` (default ja 0.5 / code 0.3 / en 0.2).
2. In every layer, each weighted domain's top ``protect_top_frac`` experts are
   always kept, so a minority domain cannot be outvoted.
3. ``protect_layers`` are kept whole (first/last layers carry the most error).
4. The remaining budget is spread over layers:
   * ``uniform`` – evenly
   * ``entropy`` – proportional to the effective number of experts the layer
     actually uses, ``exp(H)`` of its routing distribution (a simple form of
     routing-entropy allocation)
   * ``global``  – a single threshold on normalised score across layers
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..recipe import parse_layers
from .stats import RoutingStats


@dataclass
class PlanConfig:
    total_keep: int
    domain_weights: dict[str, float] = field(default_factory=lambda: {"ja": 0.5, "code": 0.3, "en": 0.2})
    protect_layers: str = ""
    protect_top_frac: float = 0.05
    min_keep: int = 64
    allocation: str = "entropy"
    saliency_prior: float = 32.0   # pseudo-count shrinking REAP means of rarely-routed experts
    criterion: str = "reap"        # "reap" (mean over routed tokens) or "mass" (expected contribution per token)


def _normalised(s: np.ndarray) -> np.ndarray:
    m = s.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(m > 0, s / m, 0.0)


def _water_fill(weights: np.ndarray, total: int, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Integer allocation proportional to ``weights`` within ``[lo, hi]`` summing to ``total``."""
    lo = lo.astype(np.int64)
    hi = hi.astype(np.int64)
    if total < lo.sum() or total > hi.sum():
        raise ValueError(f"budget {total} outside feasible range [{lo.sum()}, {hi.sum()}]")
    w = np.maximum(weights.astype(np.float64), 1e-12)
    alloc = lo.astype(np.float64)
    free = np.ones_like(w, dtype=bool)
    # iteratively assign proportionally, clamp at hi, redistribute the excess
    for _ in range(len(w) + 1):
        rem = total - alloc[~free].sum() - lo[free].sum()
        share = np.zeros_like(alloc)
        share[free] = w[free] / w[free].sum() * rem
        cand = lo + share
        over = free & (cand > hi)
        if not over.any():
            alloc[free] = cand[free]
            break
        alloc[over] = hi[over]
        free &= ~over
    floor = np.floor(alloc).astype(np.int64)
    floor = np.clip(floor, lo, hi)
    short = total - floor.sum()
    if short > 0:
        frac = alloc - floor
        for i in np.argsort(-frac):
            if short == 0:
                break
            if floor[i] < hi[i]:
                floor[i] += 1
                short -= 1
    return floor


def plan_pruning(
    stats: RoutingStats,
    cfg: PlanConfig,
    layer_ids: list[int] | None = None,
    top_k: int = 8,
) -> dict:
    L, E = stats.n_layers, stats.n_experts
    layer_ids = list(layer_ids) if layer_ids is not None else stats.layer_ids
    if len(layer_ids) != L:
        raise ValueError("layer_ids length does not match stats")

    weights = {d: w for d, w in cfg.domain_weights.items() if w > 0 and d in stats.domains and stats.has_domain_data(d)}
    if not weights:
        raise ValueError("no weighted domain has data in the stats")
    wsum = sum(weights.values())

    combined = np.zeros((L, E))
    freq_mix = np.zeros((L, E))
    forced = np.zeros((L, E), dtype=bool)
    n_force = max(0, math.ceil(cfg.protect_top_frac * E))
    for d, w in weights.items():
        if cfg.criterion == "reap":
            s = stats.saliency(d, prior=cfg.saliency_prior)
        elif cfg.criterion == "mass":
            s = stats.mass(d)
        else:
            raise ValueError(f"unknown criterion {cfg.criterion!r}")
        combined += (w / wsum) * _normalised(s)
        freq_mix += (w / wsum) * stats.frequency(d)
        if n_force:
            top = np.argsort(-s, axis=1)[:, :n_force]
            np.put_along_axis(forced, top, True, axis=1)

    protected = parse_layers(cfg.protect_layers) if cfg.protect_layers else set()
    is_prot = np.array([lid in protected for lid in layer_ids])

    lo = np.maximum(np.maximum(cfg.min_keep, top_k), forced.sum(axis=1))
    lo = np.minimum(lo, E)
    lo[is_prot] = E
    hi = np.full(L, E)

    if cfg.allocation == "uniform":
        w = np.ones(L)
    elif cfg.allocation == "entropy":
        with np.errstate(divide="ignore", invalid="ignore"):
            h = -np.where(freq_mix > 0, freq_mix * np.log(freq_mix), 0.0).sum(axis=1)
        w = np.exp(h)
    elif cfg.allocation == "global":
        w = None
    else:
        raise ValueError(f"unknown allocation {cfg.allocation!r}")

    if w is not None:
        counts = _water_fill(w, cfg.total_keep, lo, hi)
    else:
        # global threshold: rank (layer, expert) pairs by normalised score
        counts = lo.copy()
        budget = cfg.total_keep - counts.sum()
        if budget < 0:
            raise ValueError("total_keep is below the protected minimum")
        cand = []
        for l in range(L):
            order = np.argsort(-combined[l])
            for rank, e in enumerate(order):
                if rank >= lo[l]:
                    cand.append((combined[l, e], l))
        cand.sort(key=lambda x: -x[0])
        for _, l in cand[:budget]:
            counts[l] += 1

    keep: dict[int, list[int]] = {}
    retained: dict[str, list[float]] = {d: [] for d in weights}
    for l in range(L):
        k = int(counts[l])
        order = list(np.argsort(-combined[l]))
        chosen = [int(e) for e in np.flatnonzero(forced[l])]
        chosen_set = set(chosen)
        for e in order:
            if len(chosen) >= k:
                break
            if int(e) not in chosen_set:
                chosen.append(int(e))
                chosen_set.add(int(e))
        if len(chosen) > k:  # forced set larger than budget; keep best forced
            chosen = sorted(chosen, key=lambda e: -combined[l, e])[:k]
        ids = sorted(chosen)
        keep[layer_ids[l]] = ids
        for d in weights:
            retained[d].append(float(stats.frequency(d)[l, ids].sum()))

    summary = {d: {"mean_routing_mass_kept": float(np.mean(v)), "min_layer": float(np.min(v))} for d, v in retained.items()}
    return {
        "counts": {str(lid): len(ids) for lid, ids in keep.items()},
        "keep": {str(lid): ids for lid, ids in keep.items()},
        "config": asdict(cfg),
        "summary": summary,
    }


def save_plan(plan: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(plan, indent=1))
