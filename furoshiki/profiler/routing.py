"""Reference implementation of Ergo-style router selection (numpy).

Ergo uses sigmoid scores with DeepSeek-style bias-corrected top-k selection:
the bias only affects *which* experts are picked; the mixing weights come from
the unbiased scores, renormalised over the selected experts and multiplied by
``routed_scaling_factor`` (~2.83 for Ergo).

This mirrors the published description, not Amazon's code. Before trusting
profiles, check it against the official modeling code: the test
``tests/test_routing.py`` pins the behaviour we assume.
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
        w = w / w.sum(axis=1, keepdims=True)
    return idx, w * routed_scaling_factor
