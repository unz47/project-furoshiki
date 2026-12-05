"""Write a tiny random-weight Ergo GGUF for end-to-end tests of the llama.cpp tooling.

Same architecture and tensor names as Amazon Ergo (dense first block, routed experts
with a per-expert output norm, shared expert, sliding/global attention, residual
scales), just small: 4 layers, 256 hidden, 16 experts, top-4.

    python scripts/make_tiny_ergo.py out.gguf [--experts 16] [--norm-scale]

With --norm-scale, expert j's output-norm weight is the constant (1 + j/8), so the
L2 norm of its output is exactly (1 + j/8) * sqrt(hidden) -- a known answer for
checking REAP norm collection.
"""

from __future__ import annotations

import argparse

import numpy as np

import gguf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--norm-scale", action="store_true")
    ap.add_argument("--dead-experts", type=int, default=0,
                    help="the last N experts get a -1e4 selection bias in every layer, so they are never "
                         "routed: pruning exactly them must leave the logits unchanged")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    H, L, E, K = a.hidden, a.layers, a.experts, a.top_k
    n_head, n_kv, hd = 4, 2, a.hidden // 4
    ff_dense, ff_exp, ff_sh = 2 * H, H, H
    arch = "ergo"

    w = gguf.GGUFWriter(a.out, arch)
    w.add_context_length(4096)
    w.add_embedding_length(H)
    w.add_block_count(L)
    w.add_feed_forward_length(ff_dense)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_kv)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(1_000_000.0)
    w.add_expert_count(E)
    w.add_expert_used_count(K)
    w.add_leading_dense_block_count(1)
    w.add_expert_feed_forward_length(ff_exp)
    w.add_expert_shared_feed_forward_length(ff_sh)
    w.add_expert_shared_count(1)
    w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
    w.add_expert_weights_norm(True)
    w.add_expert_weights_scale(8 ** 0.5)
    w.add_sliding_window(8)
    w.add_sliding_window_pattern([(i + 1) % 4 != 0 for i in range(L)])
    w.add_file_type(gguf.LlamaFileType.ALL_F32)

    # byte-fallback SentencePiece vocab: <unk>, <s>, </s>, <0x00>..<0xFF>, plus a few pieces
    pieces = ["▁", "▁の", "▁は", "▁def", "▁the", "です", "ます"]
    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)] + pieces
    types = [gguf.TokenType.UNKNOWN, gguf.TokenType.CONTROL, gguf.TokenType.CONTROL] \
        + [gguf.TokenType.BYTE] * 256 + [gguf.TokenType.NORMAL] * len(pieces)
    scores = [0.0, 0.0, 0.0] + [-1000.0] * 256 + [-1.0] * len(pieces)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_scores(scores)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    w.add_add_bos_token(True)
    w.add_add_space_prefix(True)
    V = len(tokens)

    def r(*shape, s=0.02):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    ones = lambda n: np.ones(n, np.float32)  # noqa: E731
    T = gguf.MODEL_TENSOR

    def tn(t: gguf.MODEL_TENSOR, i: int | None = None, suffix: str = "weight") -> str:
        # take names from gguf-py so they always match the loader
        return gguf.TENSOR_NAMES[t].format(bid=i) + "." + suffix

    # numpy shapes are the reverse of llama.cpp's ne order
    w.add_tensor(tn(T.TOKEN_EMBD), r(V, H, s=1.0))
    w.add_tensor(tn(T.OUTPUT_NORM), ones(H))
    w.add_tensor(tn(T.OUTPUT), r(V, H))
    for i in range(L):
        w.add_tensor(tn(T.ATTN_NORM, i), ones(H))
        w.add_tensor(tn(T.ATTN_QKV, i), r(n_head * hd + 2 * n_kv * hd, H))
        w.add_tensor(tn(T.ATTN_OUT, i), r(H, n_head * hd))
        w.add_tensor(tn(T.ATTN_Q_NORM, i), ones(hd))
        w.add_tensor(tn(T.ATTN_K_NORM, i), ones(hd))
        w.add_tensor(tn(T.ATTN_POST_NORM, i), ones(H) * 0.5)
        w.add_tensor(tn(T.ATTN_RESID_SCALE, i), ones(H))
        w.add_tensor(tn(T.FFN_NORM, i), ones(H))
        w.add_tensor(tn(T.FFN_POST_NORM, i), ones(H) * 0.5)
        w.add_tensor(tn(T.FFN_RESID_SCALE, i), ones(H))
        if i == 0:
            w.add_tensor(tn(T.FFN_UP, i), r(ff_dense, H))
            w.add_tensor(tn(T.FFN_DOWN, i), r(H, ff_dense))
        else:
            w.add_tensor(tn(T.FFN_GATE_INP, i), r(E, H, s=1.0))
            bias = r(E, s=0.1)
            if a.dead_experts:
                bias[E - a.dead_experts:] = -1e4
            w.add_tensor(tn(T.FFN_EXP_PROBS_B, i, "bias"), bias)
            w.add_tensor(tn(T.FFN_UP_EXP, i), r(E, ff_exp, H, s=0.1))
            w.add_tensor(tn(T.FFN_DOWN_EXP, i), r(E, H, ff_exp, s=0.1))
            if a.norm_scale:
                norm = np.repeat((1.0 + np.arange(E) / 8.0)[:, None], H, axis=1).astype(np.float32)
            else:
                norm = np.ones((E, H), np.float32)
            w.add_tensor(tn(T.FFN_POST_EXP_NORM, i), norm)
            w.add_tensor(tn(T.FFN_UP_SHEXP, i), r(ff_sh, H, s=0.1))
            w.add_tensor(tn(T.FFN_DOWN_SHEXP, i), r(H, ff_sh, s=0.1))
            w.add_tensor(tn(T.FFN_POST_SHEXP_NORM, i), ones(H))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}: {L} layers, hidden {H}, {E} experts top-{K}, vocab {V}")


if __name__ == "__main__":
    main()
