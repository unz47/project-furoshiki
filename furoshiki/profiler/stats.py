"""Per-domain routing statistics for MoE layers.

For every (domain, layer, expert) we accumulate:

* ``count``    – how many tokens were routed to the expert
* ``gate_sum`` – sum of the router weights it received
* ``reap_sum`` – sum of ``gate * ||expert_output||_2`` (REAP saliency numerator)

REAP saliency (Lasby et al., 2025) of expert *j* is the mean, over the tokens
routed to *j*, of ``g_j(x) * ||f_j(x)||``. Keeping the statistics per domain
(``ja`` / ``code`` / ``en`` …) is the point of this project: an expert that is
rare in English but carries Japanese should not be pruned on English traffic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class RoutingStats:
    def __init__(self, n_layers: int, n_experts: int, domains: list[str], layer_ids: list[int] | None = None):
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.domains = list(domains)
        self.layer_ids = list(layer_ids) if layer_ids is not None else list(range(n_layers))
        shape = (len(self.domains), n_layers, n_experts)
        self.count = np.zeros(shape, dtype=np.float64)
        self.gate_sum = np.zeros(shape, dtype=np.float64)
        self.reap_sum = np.zeros(shape, dtype=np.float64)
        self.tokens = np.zeros((len(self.domains), n_layers), dtype=np.float64)

    # ------------------------------------------------------------------ update
    def _d(self, domain: str) -> int:
        if domain not in self.domains:
            raise KeyError(f"unknown domain {domain!r}; have {self.domains}")
        return self.domains.index(domain)

    def update(
        self,
        layer: int,
        domain: str,
        topk_idx: np.ndarray,
        topk_w: np.ndarray,
        out_norm: np.ndarray | None = None,
    ) -> None:
        """Add one batch of routing decisions.

        ``layer`` is the 0-based position in ``layer_ids``. ``topk_idx`` and
        ``topk_w`` are ``[tokens, k]``; ``out_norm`` (same shape) holds
        ``||f_j(x)||`` of each selected expert, or ``None`` for gate-only stats.
        """
        d = self._d(domain)
        idx = np.asarray(topk_idx).reshape(-1)
        w = np.asarray(topk_w, dtype=np.float64).reshape(-1)
        if idx.shape != w.shape:
            raise ValueError("topk_idx and topk_w must have the same shape")
        np.add.at(self.count[d, layer], idx, 1.0)
        np.add.at(self.gate_sum[d, layer], idx, w)
        if out_norm is not None:
            n = np.asarray(out_norm, dtype=np.float64).reshape(-1)
            np.add.at(self.reap_sum[d, layer], idx, w * n)
        else:
            np.add.at(self.reap_sum[d, layer], idx, w)
        self.tokens[d, layer] += np.asarray(topk_idx).shape[0]

    def merge(self, other: "RoutingStats") -> None:
        if other.domains != self.domains or other.count.shape != self.count.shape:
            raise ValueError("incompatible stats")
        self.count += other.count
        self.gate_sum += other.gate_sum
        self.reap_sum += other.reap_sum
        self.tokens += other.tokens

    # ---------------------------------------------------------------- queries
    def saliency(self, domain: str, prior: float = 0.0) -> np.ndarray:
        """REAP saliency ``[layers, experts]`` (0 for never-routed experts).

        REAP is a mean over the tokens routed to an expert, so an expert seen a
        handful of times with a large gate can outrank a workhorse. ``prior``
        shrinks each expert's mean toward 0 as if it had ``prior`` extra routed
        tokens with zero contribution: rarely-seen experts need evidence.
        """
        d = self._d(domain)
        denom = self.count[d] + prior
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(denom > 0, self.reap_sum[d] / denom, 0.0)
        return s

    def mass(self, domain: str) -> np.ndarray:
        """Expected contribution per token: ``reap_sum / tokens`` (REAP mean x routing frequency).

        In Ergo every expert output passes a per-expert RMSNorm, so ``||f_j(x)||``
        is nearly constant per expert and REAP reduces to a gate mean that
        ignores how often the expert fires. ``mass`` keeps the frequency.
        """
        d = self._d(domain)
        tok = self.tokens[d][:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(tok > 0, self.reap_sum[d] / tok, 0.0)

    def frequency(self, domain: str) -> np.ndarray:
        """Fraction of the domain's routing slots that went to each expert."""
        d = self._d(domain)
        tot = self.count[d].sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(tot > 0, self.count[d] / tot, 0.0)

    def entropy(self, domain: str) -> np.ndarray:
        """Shannon entropy (nats) of each layer's routing distribution."""
        p = self.frequency(domain)
        with np.errstate(divide="ignore", invalid="ignore"):
            h = -np.where(p > 0, p * np.log(p), 0.0).sum(axis=1)
        return h

    def has_domain_data(self, domain: str) -> bool:
        return bool(self.tokens[self._d(domain)].sum() > 0)

    # ------------------------------------------------------------------- io
    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            count=self.count,
            gate_sum=self.gate_sum,
            reap_sum=self.reap_sum,
            tokens=self.tokens,
            domains=np.array(self.domains),
            layer_ids=np.array(self.layer_ids),
        )

    @classmethod
    def load(cls, path: str | Path) -> "RoutingStats":
        z = np.load(path, allow_pickle=False)
        domains = [str(x) for x in z["domains"]]
        _, n_layers, n_experts = z["count"].shape
        s = cls(n_layers, n_experts, domains, [int(x) for x in z["layer_ids"]])
        s.count, s.gate_sum, s.reap_sum, s.tokens = z["count"], z["gate_sum"], z["reap_sum"], z["tokens"]
        return s
