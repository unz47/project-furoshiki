"""Reference implementation of Ergo-style router selection (numpy).

Matches ``ErgoTopkRouter`` in transformers (verified 2026-12-05): sigmoid
scores; ``e_score_correction_bias`` is added for *selection only*; the mixing
weights are the unbiased scores of the selected experts, renormalised
(eps 1e-20) and multiplied by ``routed_scaling_factor`` (sqrt(8) for Ergo).
llama.cpp implements the same with gating=SIGMOID, weights_norm=true.
"""

from __future__ import annotations

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def select_experts(
    router_logits: np.ndarray,
    top_k: int,
    selection_bias: np.ndarray | None = None,
    routed_scaling_factor: float = 1.0,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(topk_idx, topk_weight)`` of shape ``[tokens, top_k]``."""
    scores = sigmoid(np.asarray(router_logits, dtype=np.float64))
    choice = scores if selection_bias is None else scores + selection_bias[None, :]
    idx = np.argpartition(-choice, top_k - 1, axis=1)[:, :top_k]
    # order selected experts by choice score (stable, for readability)
    order = np.argsort(-np.take_along_axis(choice, idx, axis=1), axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    w = np.take_along_axis(scores, idx, axis=1)
    if normalize:
        w = w / (w.sum(axis=1, keepdims=True) + 1e-20)
    return idx, w * routed_scaling_factor
