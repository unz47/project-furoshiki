"""Checkpoint surgery: drop routed experts from a safetensors checkpoint.

Works shard by shard and streams expert slices straight from a memory map, so
a 600 GB checkpoint never has to fit in RAM. Only the standard library and
numpy are used (no torch); dtypes are handled as raw bytes, so BF16, FP8 and
packed MXFP4 blocks/scales are all sliced exactly.

Which tensors are touched: every tensor of a MoE layer's FFN (matched by
``layer_regex``) except shared-expert tensors. The expert axis is axis 0 when
its size equals ``n_experts`` (stacked experts, per-expert norms, packed MXFP4
blocks and scales, HF router ``[E, H]``), otherwise the single axis of that size
(original-format router ``gate_kernel`` stored ``[H, E]``). Anything else is
copied unchanged.
"""

from __future__ import annotations

import json
import mmap
import re
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DTYPE_SIZE = {
    "F64": 8, "I64": 8, "U64": 8,
    "F32": 4, "I32": 4, "U32": 4,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
}
_UINT = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}

DEFAULT_LAYER_REGEX = r"(?:^|\.)layers\.(\d+)\.(?:feed_forward|mlp)\."


# ----------------------------------------------------------------------------- io
def read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header, 8 + n


def _encode_header(header: dict) -> bytes:
    raw = json.dumps(header, separators=(",", ":")).encode()
    pad = (8 - len(raw) % 8) % 8
    return raw + b" " * pad


@dataclass
class Plan:
    keep: dict[int, list[int]]     # absolute layer id -> kept expert ids (sorted)

    @classmethod
    def load(cls, path: str | Path) -> "Plan":
        d = json.loads(Path(path).read_text())
        return cls({int(k): sorted(int(e) for e in v) for k, v in d["keep"].items()})


def expert_axis(name: str, shape: list[int], n_experts: int) -> int | None:
    if "shared" in name:
        return None
    if shape and shape[0] == n_experts:
        return 0
    axes = [i for i, s in enumerate(shape) if s == n_experts]
    if len(axes) == 1:
        return axes[0]
    if len(axes) > 1:
        raise ValueError(f"{name}: ambiguous expert axis in shape {shape}")
    return None


@dataclass
class TensorJob:
    name: str
    dtype: str
    shape: list[int]
    src_off: tuple[int, int]
    axis: int | None
    ids: list[int] | None

    @property
    def new_shape(self) -> list[int]:
        if self.axis is None or self.ids is None:
            return list(self.shape)
        s = list(self.shape)
        s[self.axis] = len(self.ids)
        return s

    @property
    def new_nbytes(self) -> int:
        n = DTYPE_SIZE[self.dtype]
        for d in self.new_shape:
            n *= d
        return n


def plan_shard(header: dict, plan: Plan, n_experts: int, layer_regex: str) -> list[TensorJob]:
    rx = re.compile(layer_regex)
    jobs = []
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype, shape, off = meta["dtype"], meta["shape"], tuple(meta["data_offsets"])
        if dtype not in DTYPE_SIZE:
            raise ValueError(f"{name}: unsupported dtype {dtype}")
        axis = ids = None
        m = rx.search(name)
        if m and int(m.group(1)) in plan.keep:
            axis = expert_axis(name, shape, n_experts)
            if axis is not None:
                ids = plan.keep[int(m.group(1))]
                if len(ids) == n_experts:
                    axis = ids = None  # layer kept whole: plain copy
        jobs.append(TensorJob(name, dtype, shape, off, axis, ids))
    jobs.sort(key=lambda j: j.src_off[0])
    return jobs


def _write_job(out, mm: mmap.mmap, base: int, job: TensorJob) -> None:
    start, end = job.src_off
    if job.axis is None:
        # stream plain copies in 256 MiB chunks
        pos = base + start
        stop = base + end
        while pos < stop:
            n = min(stop - pos, 256 << 20)
            out.write(mm[pos : pos + n])
            pos += n
        return
    item = DTYPE_SIZE[job.dtype]
    if job.axis == 0:
        row = item
        for d in job.shape[1:]:
            row *= d
        for e in job.ids:
            a = base + start + e * row
            out.write(mm[a : a + row])
        return
    # other axis (small tensors such as an [H, E] router): slice in memory
    arr = np.frombuffer(mm, dtype=_UINT[item], count=(end - start) // item, offset=base + start)
    arr = arr.reshape(job.shape)
    out.write(np.ascontiguousarray(np.take(arr, job.ids, axis=job.axis)).tobytes())


def prune_shard(src: Path, dst: Path, plan: Plan, n_experts: int, layer_regex: str = DEFAULT_LAYER_REGEX) -> dict:
    header, base = read_header(src)
    jobs = plan_shard(header, plan, n_experts, layer_regex)
    new_header: dict = {}
    if "__metadata__" in header:
        new_header["__metadata__"] = header["__metadata__"]
    off = 0
    for j in jobs:
        new_header[j.name] = {"dtype": j.dtype, "shape": j.new_shape, "data_offsets": [off, off + j.new_nbytes]}
        off += j.new_nbytes
    hb = _encode_header(new_header)
    with open(src, "rb") as f, open(dst, "wb") as out:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            out.write(struct.pack("<Q", len(hb)))
            out.write(hb)
            for j in jobs:
                _write_job(out, mm, base, j)
        finally:
            mm.close()
    sliced = sum(1 for j in jobs if j.axis is not None)
    return {"tensors": len(jobs), "sliced": sliced, "bytes_in": src.stat().st_size, "bytes_out": dst.stat().st_size}


def prune_checkpoint(
    src_dir: str | Path,
    dst_dir: str | Path,
    plan_path: str | Path,
    n_experts: int = 256,
    layer_regex: str = DEFAULT_LAYER_REGEX,
    dry_run: bool = False,
) -> dict:
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    plan = Plan.load(plan_path)
    shards = sorted(src_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors files in {src_dir}")

    if dry_run:
        total_in = total_out = sliced = 0
        for s in shards:
            header, _ = read_header(s)
            for j in plan_shard(header, plan, n_experts, layer_regex):
                total_in += j.src_off[1] - j.src_off[0]
                total_out += j.new_nbytes
                sliced += j.axis is not None
        return {"shards": len(shards), "sliced_tensors": sliced, "gb_in": total_in / 1e9, "gb_out": total_out / 1e9}

    dst_dir.mkdir(parents=True, exist_ok=True)
    report = {"shards": []}
    for s in shards:
        r = prune_shard(s, dst_dir / s.name, plan, n_experts, layer_regex)
        r["shard"] = s.name
        report["shards"].append(r)
        print(f"{s.name}: {r['sliced']} sliced / {r['tensors']} tensors, "
              f"{r['bytes_in'] / 1e9:.2f} -> {r['bytes_out'] / 1e9:.2f} GB")

    # copy everything else (tokenizer, generation config, license, ...) and fix config/index
    for p in src_dir.iterdir():
        if p.suffix == ".safetensors" or p.name in ("config.json", "model.safetensors.index.json"):
            continue
        if p.is_file():
            shutil.copy2(p, dst_dir / p.name)
    _write_config(src_dir, dst_dir, plan, n_experts)
    _write_index(src_dir, dst_dir)
    return report


def _write_config(src_dir: Path, dst_dir: Path, plan: Plan, n_experts: int) -> None:
    cfg_path = src_dir / "config.json"
    if not cfg_path.exists():
        return
    cfg = json.loads(cfg_path.read_text())
    counts = {l: len(ids) for l, ids in plan.keep.items()}
    distinct = set(counts.values())
    if len(distinct) == 1:
        cfg["num_experts"] = distinct.pop()
    else:
        cfg["num_experts"] = max(distinct)  # loaders must read the per-layer counts below
    cfg["furoshiki"] = {
        "original_num_experts": n_experts,
        "experts_per_layer": {str(l): c for l, c in sorted(counts.items())},
        "kept_expert_ids": {str(l): ids for l, ids in sorted(plan.keep.items())},
        "uniform": len(set(counts.values())) == 1,
    }
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2))


def _write_index(src_dir: Path, dst_dir: Path) -> None:
    idx = src_dir / "model.safetensors.index.json"
    if not idx.exists():
        return
    d = json.loads(idx.read_text())
    total = 0
    for shard in set(d["weight_map"].values()):
        if (dst_dir / shard).exists():
            h, _ = read_header(dst_dir / shard)
            total += sum(m["data_offsets"][1] - m["data_offsets"][0] for k, m in h.items() if k != "__metadata__")
    d.setdefault("metadata", {})["total_size"] = total
    (dst_dir / idx.name).write_text(json.dumps(d, indent=2))
