"""Fixed-state R comparisons and independent functional-PCA invariants.

The JSON fixture is generated once by fixtures/generate_lbm_alignment.R.
R's original inprod uses a 1e-4 adaptive tolerance; exact Gram/PCA invariants
below use tighter tolerances and do not inherit its quadrature approximation.
No full LBM or FEM model is fitted by these tests.
"""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from GENetLib.fda_func import (
    create_bspline_basis,
    create_fourier_basis,
    fd,
    eval_fd,
)

from BiFuncLib._fda_compat import basis_gram

lbm = importlib.import_module("BiFuncLib.lbm_main_func")
wrapper = importlib.import_module("BiFuncLib.lbm_bifunc")
REFERENCE = json.loads(
    (
        Path(__file__).parent / "fixtures/lbm_alignment_reference.json"
    ).read_text()
)


def test_fourier_pca_matches_r_reference_and_covariance():
    coefficients = np.asarray(REFERENCE["coefficients"])
    obj = fd(coefficients.copy(), create_fourier_basis([0, 1], 5))
    result = lbm.mypca_fd(obj)
    assert_allclose(result["Wmat"], np.eye(5), atol=0, rtol=0)
    assert_allclose(result["values"], REFERENCE["pca"]["values"], atol=1e-6)
    assert np.all(np.diff(result["values"]) <= 0)
    assert np.all(result["values"] >= 0)
    assert_allclose(
        result["U"].T @ result["Wmat"] @ result["U"], np.eye(5), atol=1e-12
    )
    assert_allclose(
        np.cov(result["scores"], rowvar=False),
        np.diag(result["values"]),
        atol=1e-12,
    )
    assert np.array_equal(obj["coefs"], coefficients)
    assert {
        "values",
        "harmonics",
        "scores",
        "U",
        "varprop",
        "meanfd",
        "Wmat",
    } == result.keys()


def test_spline_gram_and_pca_have_correct_geometry():
    basis = create_bspline_basis([0, 1], 5, norder=4)
    W = basis_gram(basis)
    assert_allclose(W, REFERENCE["spline_gram"], atol=1e-13, rtol=1e-12)
    obj = fd(np.asarray(REFERENCE["coefficients"]), basis)
    result = lbm.mypca_fd(obj)
    assert_allclose(result["U"].T @ W @ result["U"], np.eye(5), atol=1e-12)
    # C @ chol(W), without transposing the upper factor, fails this invariant.
    assert_allclose(
        np.cov(result["scores"], rowvar=False),
        np.diag(result["values"]),
        atol=1e-12,
    )


def fixed_state():
    ref = REFERENCE["fixed_state"]
    X = np.asarray(ref["X_flat"]).reshape(ref["shape"], order="F")
    Z, W = np.asarray(ref["Z"]), np.asarray(ref["W"])
    mu = np.zeros((2, 2, 3))
    a, b, d = (np.zeros((2, 2)) for _ in range(3))
    Q = [[None] * 2 for _ in range(2)]
    Wmat = [[None] * 2 for _ in range(2)]
    basis = create_fourier_basis([0, 1], 3)
    for k in range(2):
        for l in range(2):
            x = lbm._block_matrix(X, Z[:, k] == 1, W[:, l] == 1)
            dc = lbm.mypca_fd(fd(x.T, basis))
            dim = lbm.cattell(dc["values"])
            mu[k, l] = x.mean(axis=0)
            d[k, l] = dim
            a[k, l] = dc["values"][:dim].mean()
            b[k, l] = dc["values"][dim:].mean()
            Q[k][l] = dc["U"][:, :dim]
            Wmat[k][l] = dc["Wmat"]
    return X, Z, W, mu, a, b, d, Q, Wmat


def test_fixed_group_pca_estep_and_likelihood_match_original_r():
    X, Z, W, mu, a, b, d, Q, Wmat = fixed_state()
    priors = np.ones(2) / 2
    ref = REFERENCE["fixed_state"]
    assert_allclose(mu, ref["mu"], atol=1e-12)
    assert_allclose(a, ref["a"], atol=1e-5)
    assert_allclose(b, ref["b"], atol=1e-5)
    assert np.array_equal(d, ref["d"])
    for k in range(2):
        for l in range(2):
            assert_allclose(
                Q[k][l] @ Q[k][l].T, ref["projectors"][k][l], atol=1e-5
            )
    assert_allclose(
        lbm.estep_Z(X, priors, priors, mu, a, b, d, Q, W, Wmat),
        ref["Pz"],
        atol=1e-8,
    )
    assert_allclose(
        lbm.estep_W(X, priors, priors, mu, a, b, d, Q, Z, Wmat),
        ref["Pw"],
        atol=1e-8,
    )
    assert_allclose(
        lbm.compute_complete_likelihood(
            X, priors, priors, mu, a, b, d, Q, Z, W, Wmat
        ),
        ref["lik"],
        atol=1e-5,
    )


def test_cached_internal_pca_matches_complete_public_result():
    obj = fd(
        np.asarray(REFERENCE["coefficients"]), create_fourier_basis([0, 1], 5)
    )
    complete = lbm.mypca_fd(obj)
    geometry = lbm._pca_geometry(obj)
    internal = lbm._mypca_fd_core(obj, geometry=geometry, full=False)
    assert internal.keys() == {"values", "U", "Wmat"}
    assert internal["Wmat"] is geometry[0]
    for key in internal:
        assert np.array_equal(internal[key], complete[key])


def test_r_iteration_boundary_and_first_occurrence_mode_tie():
    likelihood = np.zeros(50)
    assert not lbm._sem_converged(likelihood, 24, burn=25)
    assert lbm._sem_converged(likelihood, 25, burn=25)
    likelihood[25] = 1
    assert not lbm._sem_converged(likelihood, 25, burn=25)
    assert lbm.mode(np.array([2, 1, 1, 2])) == 2
    assert np.array_equal(lbm.dummy(np.array([0, 1]) + 1, 2), np.eye(2))


def test_singleton_assignment_groups_are_two_dimensional():
    X, Z, _, mu, a, b, d, Q, Wmat = fixed_state()
    W = np.array([[1, 0], [0, 1], [0, 1], [0, 1]])
    pz = lbm.estep_Z(X, np.ones(2) / 2, np.ones(2) / 2, mu, a, b, d, Q, W, Wmat)
    Z = np.array([[1, 0], [0, 1], [0, 1], [0, 1]])
    pw = lbm.estep_W(X, np.ones(2) / 2, np.ones(2) / 2, mu, a, b, d, Q, Z, Wmat)
    assert pz.shape == pw.shape == (4, 2)
    assert np.isfinite(pz).all() and np.isfinite(pw).all()
    assert_allclose(pz.sum(axis=1), 1)
    assert_allclose(pw.sum(axis=1), 1)


def test_grid_order_and_failure_diagnostics(monkeypatch):
    visited = []

    def model(data, K, L, **kwargs):
        visited.append((K, L))
        if (K, L) == (3, 3):
            raise ArithmeticError("fixed failure fixture")
        return {
            "K": K,
            "L": L,
            "icl": 0.0,
            "allPrms": {"Alphas": np.zeros((1, K))},
        }

    monkeypatch.setattr(wrapper, "lbm_main_func", model)
    with pytest.warns(UserWarning, match="fixed failure fixture"):
        result = wrapper.lbm_bifunc(np.zeros((4, 4, 3)), [2, 3], [3, 4])
    assert visited == [(2, 3), (3, 3), (2, 4), (3, 4)]
    assert (result["K"], result["L"]) == (2, 3)
    assert result["model_diagnostics"][1]["status"] == "failed"
    assert "ArithmeticError" in result["model_diagnostics"][1]["error"]
    assert all(item is not result for item in result["allRes"])


def test_multivariate_harmonics_are_valid_objects_for_each_basis():
    coefficients = np.asarray(REFERENCE["coefficients"])
    first = fd(coefficients[:3], create_fourier_basis([0, 1], 3))
    second = fd(coefficients, create_bspline_basis([0, 1], 5, norder=4))
    result = lbm.mypca_fd([first, second])
    assert isinstance(result["harmonics"], list)
    assert len(result["harmonics"]) == 2
    for count, harmonic in zip([3, 5], result["harmonics"]):
        assert harmonic["coefs"].shape == (count, 8)
        assert np.asarray(eval_fd([0.2, 0.6], harmonic)).shape == (2, 8)
    assert_allclose(
        np.cov(result["scores"], rowvar=False),
        np.diag(result["values"]),
        atol=1e-12,
    )


def test_functional_likelihood_is_invariant_to_basis_coordinates():
    X, Z, W, mu, a, b, d, Q, Wmat = fixed_state()
    alpha, beta = np.array([0.2, 0.8]), np.array([0.7, 0.3])
    A = np.array([[1.2, 0.3, -0.2], [0.1, 0.8, 0.4], [0.0, 0.2, 1.4]])
    inverse = np.linalg.inv(A)
    transformed_X = X @ inverse.T
    transformed_mu = mu @ inverse.T
    transformed_Q = [[inverse @ Q[k][l] for l in range(2)] for k in range(2)]
    transformed_W = [[A.T @ Wmat[k][l] @ A for l in range(2)] for k in range(2)]
    pz = lbm.estep_Z(X, alpha, beta, mu, a, b, d, Q, W, Wmat)
    pw = lbm.estep_W(X, alpha, beta, mu, a, b, d, Q, Z, Wmat)
    assert_allclose(
        lbm.estep_Z(
            transformed_X,
            alpha,
            beta,
            transformed_mu,
            a,
            b,
            d,
            transformed_Q,
            W,
            transformed_W,
        ),
        pz,
        atol=1e-12,
    )
    assert_allclose(
        lbm.estep_W(
            transformed_X,
            alpha,
            beta,
            transformed_mu,
            a,
            b,
            d,
            transformed_Q,
            Z,
            transformed_W,
        ),
        pw,
        atol=1e-12,
    )
    original_lik = lbm.compute_complete_likelihood(
        X, alpha, beta, mu, a, b, d, Q, Z, W, Wmat
    )
    new_lik = lbm.compute_complete_likelihood(
        transformed_X,
        alpha,
        beta,
        transformed_mu,
        a,
        b,
        d,
        transformed_Q,
        Z,
        W,
        transformed_W,
    )
    assert_allclose(new_lik, original_lik, atol=1e-10)


def test_nonuniform_priors_match_enumerated_complete_likelihood():
    X, Z, W, _, _, _, _, _, _ = fixed_state()
    alpha, beta = np.array([0.2, 0.8]), np.array([0.7, 0.3])
    mu = np.zeros((2, 2, 3))
    a = b = np.full((2, 2), 2.0)
    d = np.ones((2, 2))
    Q = [[np.eye(3)[:, :1] for _ in range(2)] for _ in range(2)]
    Wmat = [[np.eye(3) for _ in range(2)] for _ in range(2)]
    pz = lbm.estep_Z(X, alpha, beta, mu, a, b, d, Q, W, Wmat)
    pw = lbm.estep_W(X, alpha, beta, mu, a, b, d, Q, Z, Wmat)
    assert_allclose(pz, np.tile(alpha, (4, 1)), atol=1e-13)
    assert_allclose(pw, np.tile(beta, (4, 1)), atol=1e-13)
    for index in range(4):
        for axis in ("row", "column"):
            log_weights = []
            for label in range(2):
                new_Z, new_W = Z.copy(), W.copy()
                target = new_Z if axis == "row" else new_W
                target[index] = np.eye(2)[label]
                log_weights.append(
                    lbm.compute_complete_likelihood(
                        X, alpha, beta, mu, a, b, d, Q, new_Z, new_W, Wmat
                    )
                )
            weights = np.exp(np.asarray(log_weights) - np.max(log_weights))
            oracle = weights / weights.sum()
            assert_allclose(
                (pz if axis == "row" else pw)[index], oracle, atol=1e-12
            )


def test_stabilized_and_averaged_mixture_weights_remain_probabilities():
    first = lbm._normalized_weights(np.maximum([0.99, 0.01], 0.05))
    second = lbm._normalized_weights(np.maximum([0.1, 0.9], 0.05))
    average = lbm._normalized_weights(np.mean([first, second], axis=0))
    for weights in (first, second, average):
        assert np.all(weights > 0)
        assert_allclose(weights.sum(), 1, atol=1e-15)
    assert_allclose(first[0] / first[1], 0.99 / 0.05)
    with pytest.raises(ValueError, match="finite and positive"):
        lbm._normalized_weights([0, 0])
