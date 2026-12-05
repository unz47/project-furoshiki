"""Read ``.frst`` files written by ``furoshiki-route-dump`` (tools/route-dump)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .stats import RoutingStats


def load_frst(path: str | Path) -> tuple[RoutingStats, dict]:
    raw = Path(path).read_bytes()
    if not raw.startswith(b"FRST1\n"):
        raise ValueError(f"{path}: not a furoshiki routes file")
    nl = raw.index(b"\n", 6)
    meta = json.loads(raw[6:nl])
    L, E, domains = meta["n_layer"], meta["n_expert"], meta["domains"]
    data = np.frombuffer(raw, dtype="<f8", offset=nl + 1)
    per = 3 * L * E + L
    if data.size != per * len(domains):
        raise ValueError(f"{path}: size mismatch ({data.size} doubles, expected {per * len(domains)})")
    count = np.zeros((len(domains), L, E))
    gate = np.zeros_like(count)
    reap = np.zeros_like(count)
    tokens = np.zeros((len(domains), L))
    for d in range(len(domains)):
        b = data[d * per : (d + 1) * per]
        count[d] = b[: L * E].reshape(L, E)
        gate[d] = b[L * E : 2 * L * E].reshape(L, E)
        reap[d] = b[2 * L * E : 3 * L * E].reshape(L, E)
        tokens[d] = b[3 * L * E :]
    moe = [l for l in range(L) if tokens[:, l].sum() > 0]   # dense layers never route
    st = RoutingStats(len(moe), E, domains, layer_ids=moe)
    st.count, st.gate_sum, st.reap_sum, st.tokens = count[:, moe], gate[:, moe], reap[:, moe], tokens[:, moe]
    return st, meta


def merge_frst(paths: list[str | Path]) -> tuple[RoutingStats, dict]:
    """Merge several dumps (e.g. one per machine or per domain) with identical layout."""
    st, meta = load_frst(paths[0])
    for p in paths[1:]:
        other, m2 = load_frst(p)
        if m2["domains"] != meta["domains"]:
            raise ValueError("domains differ between dumps; dump with the same --domain list")
        st.merge(other)
    return st, meta
