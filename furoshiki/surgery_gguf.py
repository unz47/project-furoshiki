"""Expert pruning directly on a GGUF file (any tensor type, including MXFP4/K/IQ quants).

This is the stock-llama.cpp path: ``{arch}.expert_count`` is a single value, so
every MoE layer must keep the same number of experts (``furoshiki plan --uniform``).
Expert-indexed tensors carry the expert on their outermost ggml axis, which is
numpy axis 0 in gguf-py's view, so slicing copies whole per-expert blocks and
quantized data stays bit-exact.

Requires gguf-py from a llama.cpp checkout new enough to know the architecture
(``pip install -e /path/to/llama.cpp/gguf-py``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

EXPERT_TENSORS = re.compile(
    r"^blk\.(\d+)\.(ffn_up_exps|ffn_down_exps|ffn_gate_exps|ffn_gate_up_exps|ffn_gate_inp|"
    r"exp_probs_b|ffn_post_exp_norm)\.(weight|bias)$"
)


def _load_keep(plan_path: str | Path) -> dict[int, list[int]]:
    d = json.loads(Path(plan_path).read_text())
    return {int(k): sorted(int(e) for e in v) for k, v in d["keep"].items()}


def prune_gguf(src: str | Path, dst: str | Path, plan_path: str | Path) -> dict:
    import gguf  # local import: optional dependency

    keep = _load_keep(plan_path)
    counts = {len(v) for v in keep.values()}
    if len(counts) != 1:
        raise ValueError("GGUF pruning needs the same expert count in every layer "
                         "(make the plan with `furoshiki plan --uniform`)")
    k = counts.pop()

    reader = gguf.GGUFReader(str(src))
    arch_field = reader.fields[gguf.Keys.General.ARCHITECTURE]
    arch = arch_field.contents()
    key_count = f"{arch}.expert_count"
    n_expert = int(reader.fields[key_count].contents())
    if any(max(v) >= n_expert for v in keep.values()):
        raise ValueError("plan refers to expert ids beyond the model's expert_count")

    writer = gguf.GGUFWriter(str(dst), arch=arch, endianess=reader.endianess)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vtype = field.types[0]
        sub = field.types[-1] if vtype == gguf.GGUFValueType.ARRAY else None
        val = k if field.name == key_count else field.contents()
        writer.add_key_value(field.name, val, vtype, sub_type=sub)
    writer.add_key_value("furoshiki.original_expert_count", n_expert, gguf.GGUFValueType.UINT32)
    writer.add_key_value("furoshiki.plan", Path(plan_path).name, gguf.GGUFValueType.STRING)

    # pass 1: tensor infos only (nothing is copied yet, so a 600 GB model never sits in RAM)
    jobs: list[tuple[object, list[int] | None]] = []
    sliced = 0
    bytes_in = bytes_out = 0
    for t in reader.tensors:
        data = t.data
        ids = None
        m = EXPERT_TENSORS.match(t.name)
        if m:
            layer = int(m.group(1))
            if layer not in keep:
                raise ValueError(f"plan has no entry for MoE layer {layer} ({t.name})")
            if data.shape[0] != n_expert:
                raise ValueError(f"{t.name}: expected expert axis of size {n_expert}, got shape {data.shape}")
            if k != n_expert:
                ids = keep[layer]
                sliced += 1
        shape = data.shape if ids is None else (len(ids), *data.shape[1:])
        nbytes = data.nbytes if ids is None else data.nbytes // n_expert * len(ids)
        bytes_in += t.n_bytes
        bytes_out += nbytes
        writer.add_tensor_info(t.name, shape, data.dtype, nbytes, t.tensor_type)
        jobs.append((t, ids))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    # pass 2: stream one tensor at a time
    for t, ids in jobs:
        data = t.data if ids is None else np.ascontiguousarray(t.data[ids])
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
        del data
    writer.close()
    return {"arch": arch, "experts": f"{n_expert} -> {k}", "sliced_tensors": sliced,
            "gb_in": bytes_in / 1e9, "gb_out": bytes_out / 1e9}
