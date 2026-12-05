"""Bits-per-weight of the storage formats Furoshiki plans with.

Values are the effective storage cost including block scales, as used by
GGUF (llama.cpp) and the OCP microscaling formats. They are for size
planning only; actual files add a small amount of metadata.
"""

from __future__ import annotations

BPW: dict[str, float] = {
    # unquantized
    "F32": 32.0,
    "F16": 16.0,
    "BF16": 16.0,
    # microscaling (OCP MX): 32-element blocks + 8-bit shared scale
    "MXFP8": 8.25,
    "MXFP4": 4.25,
    # GGUF legacy / k-quants
    "Q8_0": 8.5,
    "Q6_K": 6.5625,
    "Q5_K": 5.5,
    "Q4_K": 4.5,
    "Q4_0": 4.5,
    "Q3_K": 3.4375,
    "Q2_K": 2.625,
    # GGUF i-quants
    "IQ4_XS": 4.25,
    "IQ4_NL": 4.5,
    "IQ3_S": 3.4375,
    "IQ3_XXS": 3.0625,
    "IQ2_S": 2.5,
    "IQ2_XS": 2.3125,
    "IQ2_XXS": 2.0625,
    "IQ1_M": 1.75,
    "IQ1_S": 1.5625,
}


def bpw(qtype: str) -> float:
    """Return bits per weight for a quant type name (case-insensitive)."""
    key = qtype.upper()
    if key not in BPW:
        known = ", ".join(sorted(BPW))
        raise KeyError(f"unknown quant type {qtype!r}; known: {known}")
    return BPW[key]


def nbytes(n_params: float, qtype: str) -> float:
    """Storage bytes for ``n_params`` weights in ``qtype``."""
    return n_params * bpw(qtype) / 8.0
