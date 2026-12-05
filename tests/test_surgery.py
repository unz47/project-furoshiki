import json
import struct

import numpy as np
import pytest

from furoshiki.cli import main
from furoshiki.surgery import expert_axis, read_header

E, H, I, S = 8, 64, 16, 32  # experts, hidden, expert intermediate, shared intermediate


def write_safetensors(path, tensors: dict[str, tuple[str, np.ndarray]]):
    header, blobs, off = {"__metadata__": {"format": "pt"}}, [], 0
    for name, (dtype, arr) in tensors.items():
        b = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hb = json.dumps(header).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


def read_tensor(path, name):
    h, base = read_header(path)
    m = h[name]
    raw = open(path, "rb").read()[base + m["data_offsets"][0] : base + m["data_offsets"][1]]
    dt = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8}[m["dtype"]]
    return np.frombuffer(raw, dtype=dt).reshape(m["shape"])


def make_ckpt(d, rng):
    """Original-format names, as mapped by llama.cpp's Ergo converter."""
    t = {}
    t["layers.0.feed_forward.up.weight"] = ("BF16", rng.integers(0, 2**16, (I * 4, H), dtype=np.uint16))
    for l in (1, 2):
        p = f"layers.{l}.feed_forward"
        t[f"{p}.up_proj"] = ("U8", rng.integers(0, 255, (E, I, H // 2), dtype=np.uint8))          # MXFP4 blocks
        t[f"{p}.up_proj_scale"] = ("U8", rng.integers(0, 255, (E, I, E), dtype=np.uint8))          # in/32 == E: ambiguous on purpose
        t[f"{p}.down_proj"] = ("BF16", rng.integers(0, 2**16, (E, H, I), dtype=np.uint16))
        t[f"{p}.gate_kernel"] = ("F32", rng.standard_normal((H, E)).astype(np.float32))            # [in, out]
        t[f"{p}.router_bias"] = ("F32", rng.standard_normal(E).astype(np.float32))
        t[f"{p}.expert_output_norm"] = ("F32", rng.standard_normal((E, H)).astype(np.float32))
        t[f"{p}.shared_up_proj"] = ("BF16", rng.integers(0, 2**16, (H, S), dtype=np.uint16))
        t[f"{p}.shared_expert_output_norm"] = ("F32", np.ones(H, np.float32))
    t["layers.1.attention.wqkv"] = ("BF16", rng.integers(0, 2**16, (H, H), dtype=np.uint16))
    names = list(t)
    write_safetensors(d / "model-00001-of-00002.safetensors", {k: t[k] for k in names[:7]})
    write_safetensors(d / "model-00002-of-00002.safetensors", {k: t[k] for k in names[7:]})
    (d / "config.json").write_text(json.dumps({"num_experts": E, "architectures": ["ErgoForCausalLM"]}))
    (d / "tokenizer.model").write_bytes(b"tok")
    idx = {"metadata": {}, "weight_map": {k: ("model-00001-of-00002.safetensors" if i < 7 else
                                             "model-00002-of-00002.safetensors") for i, k in enumerate(names)}}
    (d / "model.safetensors.index.json").write_text(json.dumps(idx))
    return {k: v[1] for k, v in t.items()}


def test_expert_axis_rules():
    assert expert_axis("x.up_proj", [256, 4096, 4096], 256) == 0
    assert expert_axis("x.up_proj_scale", [256, 4096, 256], 256) == 0
    assert expert_axis("x.gate_kernel", [8192, 256], 256) == 1
    assert expert_axis("x.shared_up_proj", [8192, 256], 256) is None
    assert expert_axis("x.something", [8192, 8192], 256) is None


@pytest.mark.parametrize("uniform", [True, False])
def test_prune_roundtrip(tmp_path, uniform):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    orig = make_ckpt(src, np.random.default_rng(0))
    keep = {"1": [0, 3, 5], "2": [1, 2, 6]} if uniform else {"1": [0, 3, 5], "2": [0, 1, 2, 3, 4, 5, 6, 7]}
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"keep": keep, "counts": {k: len(v) for k, v in keep.items()}}))

    assert main(["prune", str(src), str(dst), "--plan", str(plan), "--n-experts", str(E)]) == 0

    s1, s2 = dst / "model-00001-of-00002.safetensors", dst / "model-00002-of-00002.safetensors"
    def get(name):
        for s in (s1, s2):
            if name in read_header(s)[0]:
                return read_tensor(s, name)
        raise KeyError(name)

    ids1 = keep["1"]
    np.testing.assert_array_equal(get("layers.1.feed_forward.up_proj"), orig["layers.1.feed_forward.up_proj"][ids1])
    np.testing.assert_array_equal(get("layers.1.feed_forward.up_proj_scale"), orig["layers.1.feed_forward.up_proj_scale"][ids1])
    np.testing.assert_array_equal(get("layers.1.feed_forward.down_proj"), orig["layers.1.feed_forward.down_proj"][ids1])
    np.testing.assert_array_equal(get("layers.1.feed_forward.gate_kernel"), orig["layers.1.feed_forward.gate_kernel"][:, ids1])
    np.testing.assert_array_equal(get("layers.1.feed_forward.router_bias"), orig["layers.1.feed_forward.router_bias"][ids1])
    np.testing.assert_array_equal(get("layers.1.feed_forward.expert_output_norm"), orig["layers.1.feed_forward.expert_output_norm"][ids1])
    # untouched tensors
    for n in ("layers.1.feed_forward.shared_up_proj", "layers.0.feed_forward.up.weight", "layers.1.attention.wqkv"):
        np.testing.assert_array_equal(get(n), orig[n])
    # layer 2: sliced or copied
    ids2 = keep["2"]
    np.testing.assert_array_equal(get("layers.2.feed_forward.down_proj"), orig["layers.2.feed_forward.down_proj"][ids2])

    cfg = json.loads((dst / "config.json").read_text())
    assert cfg["furoshiki"]["uniform"] is uniform
    assert cfg["num_experts"] == (3 if uniform else 8)
    assert (dst / "tokenizer.model").read_bytes() == b"tok"
    idx = json.loads((dst / "model.safetensors.index.json").read_text())
    assert idx["metadata"]["total_size"] > 0


def test_dry_run(tmp_path, capsys):
    src = tmp_path / "src"
    src.mkdir()
    make_ckpt(src, np.random.default_rng(1))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"keep": {"1": [0, 1], "2": [0, 1]}}))
    main(["prune", str(src), str(tmp_path / "x"), "--plan", str(plan), "--n-experts", str(E), "--dry-run"])
    r = json.loads(capsys.readouterr().out)
    assert r["sliced_tensors"] == 12  # 6 expert-indexed tensors x 2 MoE layers and r["gb_out"] < r["gb_in"]
    assert not (tmp_path / "x").exists()
