import json
from pathlib import Path

from furoshiki.cli import main
from tests.test_planner import _synthetic


def test_budget_cli(capsys):
    r = Path(__file__).parent.parent / "recipes" / "ergo" / "furoshiki-ja-s.yaml"
    assert main(["budget", str(r), "--ram", "200", "--ctx", "65536", "--bandwidth", "90"]) == 0
    out = capsys.readouterr().out
    assert "FITS" in out and "tok/s" in out


def test_plan_cli_and_recipe_roundtrip(tmp_path, capsys):
    # stats shaped like Ergo: 63 MoE layers x 256 experts, top-8
    st = _synthetic(L=63, E=256, k=8, T=300)
    st.layer_ids = list(range(1, 64))
    st.save(tmp_path / "stats.npz")
    plan_path = tmp_path / "plan.json"
    assert main(["plan", str(tmp_path / "stats.npz"), "--total", "10000",
                 "--protect", "1-2,62-63", "--out", str(plan_path)]) == 0
    plan = json.loads(plan_path.read_text())
    assert sum(plan["counts"].values()) == 10000
    recipe = tmp_path / "r.yaml"
    recipe.write_text(f"name: t\narch: ergo-1.0\nexperts:\n  keep:\n    plan: {plan_path}\n  quant: {{up: IQ2_XXS}}\n")
    assert main(["budget", str(recipe)]) == 0
    assert "10,000 / 16,128" in capsys.readouterr().out
