import pytest

from furoshiki.fit import POLICIES, fit


@pytest.mark.parametrize("target", [200, 150, 113, 90, 64])
def test_fit_respects_budget(target, tmp_path):
    d, size = fit(target, workdir=tmp_path)
    assert size <= target
    keep = d["experts"]["keep"]["default"]
    assert keep >= 8


def test_fit_is_monotone(tmp_path):
    sizes = [fit(t, workdir=tmp_path)[1] for t in (200, 160, 120, 90, 60)]
    assert sizes == sorted(sizes, reverse=True)


def test_policy_ranges_chain():
    for a, b in zip(POLICIES, POLICIES[1:]):
        assert a.keep_min == b.keep_max


def test_too_small(tmp_path):
    assert fit(10, workdir=tmp_path) is None
