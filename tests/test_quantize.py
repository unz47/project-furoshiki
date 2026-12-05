import re
from pathlib import Path

from furoshiki.quantize import build_quant_args
from furoshiki.recipe import load_recipe

R = Path(__file__).parent.parent / "recipes" / "ergo"


def ergo_gguf_tensor_names(n_layers=64):
    names = ["token_embd.weight", "output.weight", "output_norm.weight"]
    for i in range(n_layers):
        names += [f"blk.{i}.attn_qkv.weight", f"blk.{i}.attn_output.weight", f"blk.{i}.attn_norm.weight"]
        if i == 0:
            names += ["blk.0.ffn_up.weight", "blk.0.ffn_down.weight"]
        else:
            names += [f"blk.{i}.ffn_up_exps.weight", f"blk.{i}.ffn_down_exps.weight",
                      f"blk.{i}.ffn_up_shexp.weight", f"blk.{i}.ffn_down_shexp.weight",
                      f"blk.{i}.ffn_gate_inp.weight", f"blk.{i}.ffn_post_exp_norm.weight"]
    return names


def resolve(rules, name):
    """Emulate llama-quantize: lower-case pattern, regex_search, first match wins."""
    for line in rules:
        pat, typ = line.rsplit("=", 1)
        if re.search(pat.lower(), name):
            return typ
    return None


def test_every_quantizable_tensor_gets_the_recipe_type():
    r = load_recipe(R / "furoshiki-ja-s.yaml")
    qa = build_quant_args(r)
    names = ergo_gguf_tensor_names()
    assert resolve(qa.rules, "blk.30.ffn_up_exps.weight") == "iq2_xxs"
    assert resolve(qa.rules, "blk.3.ffn_down_exps.weight") == "q2_k"     # end-layer override
    assert resolve(qa.rules, "blk.62.ffn_up_exps.weight") == "q2_k"
    assert resolve(qa.rules, "blk.1.ffn_down_exps.weight") == "q2_k"
    assert resolve(qa.rules, "blk.10.ffn_up_shexp.weight") == "q4_k"
    assert resolve(qa.rules, "blk.7.attn_qkv.weight") == "q8_0"
    assert resolve(qa.rules, "blk.0.ffn_down.weight") == "q8_0"
    # no rule may hit tensors llama.cpp must keep unquantized
    for n in names:
        if "norm" in n or "gate_inp" in n:
            assert resolve(qa.rules, n) is None, n
    # layer numbers must not leak (blk.1 rule must not match blk.10..19)
    assert resolve(qa.rules, "blk.15.ffn_down_exps.weight") == "iq2_xxs"


def test_command_and_warnings():
    r = load_recipe(R / "furoshiki-ja-s.yaml")
    qa = build_quant_args(r, has_imatrix=False)
    assert any("imatrix" in w for w in qa.warnings)
    assert any("varies by layer" in w for w in qa.warnings)
    cmd = qa.command("in.gguf", "out.gguf", "types.txt", "im.gguf")
    assert "--tensor-type-file types.txt" in cmd and "--imatrix im.gguf" in cmd
    assert cmd.endswith("in.gguf out.gguf Q8_0")
