import numpy as np
import pytest

from furoshiki.profiler.planner import PlanConfig, _water_fill, plan_pruning
from furoshiki.profiler.routing import select_experts
from furoshiki.profiler.stats import RoutingStats


def _synthetic(L=6, E=32, k=4, T=4000, seed=0):
    """English uses experts 0..15, Japanese mostly 16..31 (+ a few shared)."""
    rng = np.random.default_rng(seed)
    st = RoutingStats(L, E, ["ja", "code", "en"], layer_ids=list(range(1, L + 1)))
    for l in range(L):
        for dom, lo, hi in (("en", 0, 16), ("code", 8, 24), ("ja", 16, 32)):
            logits = rng.normal(-3, 1, size=(T, E))
            logits[:, lo:hi] += 4
            idx, w = select_experts(logits, k)
            st.update(l, dom, idx, w, out_norm=np.ones_like(w))
    return st


def test_water_fill_sums_and_bounds():
    w = np.array([1.0, 2.0, 10.0, 1.0])
    out = _water_fill(w, 100, lo=np.array([10, 10, 10, 10]), hi=np.array([40, 40, 40, 40]))
    assert out.sum() == 100
    assert (out >= 10).all() and (out <= 40).all()
    assert out[2] == 40


def test_japanese_experts_survive_when_ja_weighted():
    st = _synthetic()
    cfg = PlanConfig(total_keep=6 * 16, domain_weights={"ja": 1.0}, min_keep=8, protect_top_frac=0.0, allocation="uniform")
    plan = plan_pruning(st, cfg, top_k=4)
    for ids in plan["keep"].values():
        assert set(ids) == set(range(16, 32))
    assert plan["summary"]["ja"]["mean_routing_mass_kept"] > 0.99


def test_english_only_calibration_drops_japanese():
    """Reproduces the failure mode seen in English-calibrated Ergo prunes."""
    st = _synthetic()
    en_plan = plan_pruning(st, PlanConfig(total_keep=6 * 16, domain_weights={"en": 1.0}, min_keep=8,
                                          protect_top_frac=0.0, allocation="uniform"), top_k=4)
    ja_mass = np.mean([st.frequency("ja")[l, ids].sum() for l, ids in enumerate(en_plan["keep"].values())])
    assert ja_mass < 0.2


def test_protect_top_frac_keeps_minority_domain():
    st = _synthetic()
    cfg = PlanConfig(total_keep=6 * 20, domain_weights={"en": 0.9, "ja": 0.1}, min_keep=8,
                     protect_top_frac=0.125, allocation="uniform")
    plan = plan_pruning(st, cfg, top_k=4)
    # each layer must keep ja's top 4 experts even though en dominates the weights
    for l, ids in enumerate(plan["keep"].values()):
        top_ja = set(np.argsort(-st.saliency("ja", prior=cfg.saliency_prior)[l])[:4].tolist())
        assert top_ja <= set(ids)


def test_protected_layers_and_total():
    st = _synthetic()
    cfg = PlanConfig(total_keep=150, protect_layers="1,6", min_keep=8, allocation="entropy")
    plan = plan_pruning(st, cfg, top_k=4)
    assert plan["counts"]["1"] == 32 and plan["counts"]["6"] == 32
    assert sum(plan["counts"].values()) == 150


@pytest.mark.parametrize("alloc", ["uniform", "entropy", "global"])
def test_allocations_hit_budget(alloc):
    st = _synthetic()
    plan = plan_pruning(st, PlanConfig(total_keep=120, min_keep=8, allocation=alloc), top_k=4)
    assert sum(plan["counts"].values()) == 120


def test_stats_roundtrip(tmp_path):
    st = _synthetic(L=2, E=8, k=2, T=100)
    p = tmp_path / "s.npz"
    st.save(p)
    st2 = RoutingStats.load(p)
    assert st2.domains == st.domains
    np.testing.assert_allclose(st2.saliency("ja"), st.saliency("ja"))


def test_mass_criterion_prefers_frequent_experts():
    st = RoutingStats(1, 4, ["ja"])
    # expert 0: routed 1000x with gate 0.3; expert 3: routed 2x with gate 0.9
    st.update(0, "ja", np.zeros((1000, 1), int), np.full((1000, 1), 0.3), np.ones((1000, 1)))
    st.update(0, "ja", np.full((2, 1), 3), np.full((2, 1), 0.9), np.ones((2, 1)))
    assert st.mass("ja")[0, 0] > st.mass("ja")[0, 3]
    assert st.saliency("ja")[0, 3] > st.saliency("ja")[0, 0]  # plain REAP mean is fooled
    plan = plan_pruning(st, PlanConfig(total_keep=1, domain_weights={"ja": 1}, min_keep=1,
                                       protect_top_frac=0, allocation="uniform", criterion="mass"), top_k=1)
    assert plan["keep"]["0"] == [0]
