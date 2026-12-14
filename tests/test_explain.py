"""Sanity checks for the explainers (run: python -m pytest tests/)."""
import numpy as np

from src import explain, disagreement


def _setup(seed=0):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=5)
    predict = lambda X: 1 / (1 + np.exp(-(X @ w)))
    groups = [[0], [1], [2, 3], [4]]
    vf = explain.ValueFn(predict, rng.normal(size=(20, 5)), groups)
    return vf, rng.normal(size=5)


def test_exact_shapley_efficiency():
    vf, x = _setup()
    phi = explain.exact_shapley(vf, x)
    M = vf.M
    v_full = vf(x, np.ones((1, M), np.int8))[0]
    v_empty = vf(x, np.zeros((1, M), np.int8))[0]
    assert np.isclose(phi.sum(), v_full - v_empty)


def test_kernel_shap_close_to_exact():
    vf, x = _setup()
    phi = explain.exact_shapley(vf, x)
    k = explain.kernel_shap(vf, x, np.random.default_rng(1), nsamples=2000)
    assert np.allclose(k, phi, atol=0.02)


def test_noise_floor_zero_for_identical_runs():
    A = np.random.default_rng(0).normal(size=(10, 6))
    out = disagreement.compute(A, np.stack([A, A]), np.stack([A, A]))
    assert np.allclose(out["floor"], 0) and np.allclose(out["between"], 0)
