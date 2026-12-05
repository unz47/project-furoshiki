from furoshiki.eval.fidelity import parse_kld_output
from furoshiki.eval.ja_smoke import check, extract_json, ja_ratio, load_items
from furoshiki.eval.mcq import format_prompt, parse_letter

KLD_LOG = """
====== Perplexity statistics ======
Mean PPL(Q)                   :   6.215543 ±   0.040311
Mean PPL(base)                :   6.054214 ±   0.039101
====== KL divergence statistics ======
Mean    KLD:   0.041227 ±   0.000610
Maximum KLD:  10.122811
99.0%   KLD:   0.512309
====== Token probability statistics ======
RMS Δp    :  5.012 ± 0.071 %
Same top p: 93.718 ± 0.069 %
"""


def test_parse_kld():
    r = parse_kld_output(KLD_LOG)
    assert r["kld_mean"] == 0.041227
    assert r["top1_agreement_pct"] == 93.718
    assert r["ppl_base"] == 6.054214
    assert r["kld_p99"] == 0.512309


def test_ja_ratio():
    assert ja_ratio("こんにちは") == 1.0
    assert ja_ratio("hello") == 0.0
    assert ja_ratio("Pythonで書く") == 3 / 9


def test_json_extraction_in_fences():
    t = 'はい。\n```json\n{"tool": "get_weather", "arguments": {"city": "札幌"}}\n```'
    assert extract_json(t)["tool"] == "get_weather"


def test_checks():
    ok, _ = check("- 通勤がない\n- 集中できる\n- 時間を柔軟に使える", {"bullets": 3, "ja_min": 0.7})
    assert ok
    ok, failed = check("460円です", {"regex": "460", "max_chars": 3})
    assert not ok and failed == ["max_chars"]


def test_smoke_items_are_well_formed():
    items = load_items()
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids)) >= 20
    for it in items:
        assert it["prompt"] and it["cat"] and it.get("checks")


def test_mcq_parse():
    assert parse_letter("B", 4) == "B"
    assert parse_letter("答えは C です", 4) == "C"
    assert parse_letter("Ｄ", 4) == "D"
    assert "A. x" in format_prompt({"question": "q", "choices": ["x", "y", "z", "w"], "answer": "A"})
