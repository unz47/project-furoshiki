from pathlib import Path

import pytest

from furoshiki.arch import load_arch
from furoshiki.budget import GB, estimate, memory_fit
from furoshiki.recipe import load_recipe, parse_layers

R = Path(__file__).parent.parent / "recipes" / "ergo"


def test_ergo_param_totals_match_published():
    a = load_arch("ergo-1.0")
    assert a.total_params() / 1e9 == pytest.approx(1100, rel=0.01)   # "1.1T"
    assert a.active_params() / 1e9 == pytest.approx(55, rel=0.02)    # "55B active"
    assert len(a.moe_layers) == 63
    assert a.n_global_layers == 16


def test_ergo_kv_matches_sglang_note():
    # SGLang: ~32 GiB for one max-length (1M) sequence of global-layer FP8 KV
    a = load_arch("ergo-1.0")
    assert a.kv_bytes(1_048_576, 1.0) / 1024**3 == pytest.approx(32, rel=0.01)


@pytest.mark.parametrize(
    "recipe,published_gb",
    [
        ("reference-bf16.yaml", 2215.67),  # within 0.05% once FP32 embed/router/norms are modelled
        ("reference-mxfp4.yaml", 626.0),
        ("thirdparty-compact-h-v2-approx.yaml", 207.49),
    ],
)
def test_sizes_match_published_checkpoints(recipe, published_gb):
    b = estimate(load_recipe(R / recipe))
    assert b.total_bytes / GB == pytest.approx(published_gb, rel=0.01)


def test_layer_parsing():
    assert parse_layers("1-4,61-63") == {1, 2, 3, 4, 61, 62, 63}
    assert parse_layers(7) == {7}


def test_total_spread_respects_overrides():
    r = load_recipe(R / "furoshiki-ja-s.yaml")
    keeps = {lp.layer: lp.keep for lp in r.layers}
    assert keeps[1] == keeps[2] == keeps[62] == keeps[63] == 256
    assert r.total_experts == 9000


def test_furoshiki_s_fits_200gb():
    b = estimate(load_recipe(R / "furoshiki-ja-s.yaml"))
    assert memory_fit(b, ram_gb=200, ctx=65536).fits


def test_global_layer_indices_match_transformers():
    # transformers: "sliding_attention" if (i + 1) % 4 else "full_attention"
    a = load_arch("ergo-1.0")
    assert a.global_layers[:3] == [3, 7, 11] and a.global_layers[-1] == 63
