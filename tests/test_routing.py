import numpy as np

from furoshiki.profiler.routing import select_experts, sigmoid


def test_bias_changes_selection_not_weights():
    logits = np.array([[2.0, 1.0, 0.0, -1.0]])
    bias = np.array([0.0, 0.0, 5.0, 0.0])
    idx, w = select_experts(logits, top_k=2, selection_bias=bias, routed_scaling_factor=1.0)
    assert set(idx[0]) == {0, 2}
    s = sigmoid(logits[0])
    expected = np.array([s[2], s[0]]) / (s[2] + s[0])
    np.testing.assert_allclose(np.sort(w[0]), np.sort(expected))


def test_scaling_factor():
    logits = np.zeros((3, 8))
    _, w = select_experts(logits, top_k=8, routed_scaling_factor=2.83)
    np.testing.assert_allclose(w.sum(axis=1), 2.83)
