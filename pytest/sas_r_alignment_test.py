"""Small deterministic R fixtures and stubbed CV; no full model/CV fits."""

from copy import deepcopy
import importlib
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

sm = importlib.import_module("BiFuncLib.sas_main_func")
sb = importlib.import_module("BiFuncLib.sas_bifunc")
FIXTURES = Path(__file__).parent / "fixtures" / "sas_r_reference"
pytestmark = pytest.mark.filterwarnings(
    "ignore:the matrix subclass.*:PendingDeprecationWarning"
)


def read(name):
    name = name.replace("Gamma", "covariance").replace("gamma", "effects")
    return np.loadtxt(FIXTURES / f"{name}.csv", delimiter=",", ndmin=2)


def state(G):
    prefix = f"G{G}_"
    X, grid = read("X"), read("grid").ravel()
    data, grid = sm._sas_prepare_data(X, grid=grid)
    N, q = X.shape[1], 5
    parameters = {name: read(prefix + name) for name in ("mu", "Gamma")}
    parameters.update(
        pi=read(prefix + "pi").ravel(), sigma=read(prefix + "sigma").item()
    )
    variables = {name: read(prefix + name) for name in ("gcov", "gprod")}
    variables.update(
        gamma=read(prefix + "gamma").reshape((N, G, q), order="F"),
        piigivej=read(prefix + "posterior"),
    )
    FullS = read(prefix + "FullS")
    return {
        "data": data,
        "grid": grid,
        "parameters": parameters,
        "vars": variables,
        "FullS": FullS,
        "S": FullS[data["timeindex"] - 1],
        "W": read(prefix + "W"),
        "P_tot": read(prefix + "P_tot"),
        "AW_vec": read(prefix + "AW_vec").ravel(),
    }


@pytest.mark.parametrize("G", [1, 2, 3])
def test_r_pair_operator_and_fixed_label_initialization(G, monkeypatch):
    monkeypatch.setattr(
        sm,
        "batched_kmeans",
        lambda *a, **k: pytest.fail("fixed labels must bypass kmeans"),
    )
    X, grid = read("init_X"), read("grid").ravel()
    data, grid = sm._sas_prepare_data(X, grid=grid)
    labels = read(f"G{G}_init_labels").ravel().astype(int)
    result = sm.sasfclust_init(
        data,
        pert=0.02,
        grid=grid,
        q=5,
        G=G,
        der=2,
        gamma_ada=1,
        init_labels=labels,
    )
    for name in ("FullS", "W", "AW_vec", "P_tot"):
        actual = (
            result[name].toarray()
            if hasattr(result[name], "toarray")
            else result[name]
        )
        expected = read(f"G{G}_init_{name}")
        if np.ndim(actual) == 1:
            expected = expected.ravel()
        assert_allclose(actual, expected, rtol=2e-9, atol=2e-9, err_msg=name)
    for name in ("mu", "Gamma", "pi", "sigma"):
        expected = read(f"G{G}_init_{name}")
        actual = np.asarray(result["parameters"][name])
        expected = expected.reshape(actual.shape)
        assert_allclose(actual, expected, rtol=2e-9, atol=2e-9, err_msg=name)
    expected_gamma = read(f"G{G}_init_gamma").reshape((6, G, 5), order="F")
    assert_allclose(
        result["vars"]["gamma"], expected_gamma, rtol=2e-9, atol=2e-9
    )


@pytest.mark.parametrize("G", [2, 3])
def test_r_fixed_state_helpers_and_one_mstep(G):
    fixture = state(G)
    p, v, data, S = (
        fixture["parameters"],
        fixture["vars"],
        fixture["data"],
        fixture["S"],
    )
    prefix = f"G{G}_"
    n_i = np.full(3, 6)
    args = (
        data["x"],
        data["curve"],
        data["timeindex"],
        S,
        v["piigivej"],
        v["gcov"],
        n_i,
        v["gamma"],
    )
    num, den = sm.get_numden(*args)
    assert_allclose(num, read(prefix + "num").ravel(), rtol=2e-12, atol=2e-12)
    assert_allclose(den, read(prefix + "den"), rtol=2e-12, atol=2e-12)
    assert_allclose(
        sm.get_sigma(*args, p["mu"]),
        read(prefix + "noise").item(),
        rtol=2e-12,
        atol=2e-12,
    )
    ll_args = dict(parameters=p, data=data, vars_=v, FullS=fixture["FullS"])
    assert_allclose(
        sm.loglik(**ll_args),
        read(prefix + "raw_loglik").item(),
        rtol=2e-12,
        atol=2e-12,
    )
    assert_allclose(
        sm.loglik(
            **ll_args,
            W=fixture["W"],
            AW_vec=fixture["AW_vec"],
            P_tot=fixture["P_tot"],
            lambda_s=0.03,
            lambda_l=0.07,
        ),
        read(prefix + "loglik").ravel(),
        rtol=0,
        atol=1e-12,
    )
    updated = sm.sasfclust_Mstep(
        deepcopy(p),
        data,
        deepcopy(v),
        S,
        1e-7,
        False,
        0.03,
        0.07,
        fixture["W"],
        fixture["AW_vec"],
        fixture["P_tot"],
        {"eps_diff": 1e-6, "MAX_iter_LQA": 3, "eps_LQA": 0},
        0,
        None,
        "diagonal",
    )
    for name in ("mu", "Gamma", "pi", "sigma"):
        actual = np.asarray(updated[name])
        expected = read(prefix + "mstep_" + name).reshape(actual.shape)
        assert_allclose(actual, expected, rtol=2e-11, atol=2e-11, err_msg=name)
    after_e = sm.sasfclust_Estep(deepcopy(p), data, deepcopy(v), S, False)
    assert_allclose(
        after_e["gamma"],
        read(prefix + "estep_gamma").reshape((3, G, 5), order="F"),
        rtol=2e-11,
        atol=2e-11,
    )
    for key, name in (
        ("piigivej", "posterior"),
        ("gprod", "gprod"),
        ("gcov", "gcov"),
    ):
        assert_allclose(
            after_e[key], read(prefix + "estep_" + name), rtol=2e-11, atol=2e-11
        )


def test_r_unsorted_msd_rule_and_fold_group_boundaries():
    assert_allclose(
        sm.get_msdrule(
            read("msd_scores").ravel(),
            read("msd_sds").ravel(),
            read("msd_combinations"),
            1,
            0,
            1,
        ),
        read("msd_result").ravel(),
    )
    permutation = np.array([11, 2, 7, 4, 9, 1, 5, 10, 3, 8, 6]) - 1
    actual = sb._sas_fold_groups(11, 3, permutation)
    expected = read("fold_groups").astype(int)
    for index, group in enumerate(actual):
        assert_array_equal(group, expected[expected[:, 0] == index, 1])


def stub_cv(monkeypatch):
    calls = []

    def fit(**kwargs):
        calls.append(kwargs)
        return {
            "mod": {
                "parameters": {},
                "vars": {},
                "FullS": None,
                "W": None,
                "AW_vec": None,
                "P_tot": None,
            }
        }

    monkeypatch.setattr(sb, "sas_bifunc", fit)
    monkeypatch.setattr(
        sb, "loglik", lambda **kwargs: float(np.sum(kwargs["X"]))
    )
    monkeypatch.setattr(sb, "get_zero", lambda _: 0.0)
    return calls


def test_default_cv_grids_support_negative_powers_without_fitting(monkeypatch):
    calls = stub_cv(monkeypatch)
    sb.sas_bifunc_cv(
        np.arange(18).reshape(3, 6),
        q=5,
        K_fold=2,
        fold_plan=[[0, 2, 4], [1, 3, 5]],
    )
    assert len(calls) == 24
    assert_allclose(
        sorted({call["lambda_s"] for call in calls}), [1e-5, 1e-4, 1e-3]
    )
    assert_allclose(
        sorted({call["lambda_l"] for call in calls}), [0.1, 1, 10, 100]
    )


def test_fixed_folds_candidate_order_and_fit_count_without_fitting(monkeypatch):
    calls = stub_cv(monkeypatch)
    monkeypatch.setattr(
        np.random,
        "permutation",
        lambda *a: pytest.fail("fixed folds must not draw randomness"),
    )
    X = np.arange(33).reshape(3, 11)
    plan = [[0, 4, 9], [1, 2, 5, 7], [3, 6, 8, 10]]
    out = sb.sas_bifunc_cv(
        X,
        q=5,
        G_seq=[3, 2],
        lambda_s_seq=[0.005, 0.001],
        lambda_l_seq=[0.1, 0.01],
        K_fold=3,
        fold_plan=plan,
    )
    assert_array_equal(out["comb_list"], read("msd_combinations"))
    assert len(calls) == 8 * 3
    for candidate in range(8):
        for fold in range(3):
            train = np.concatenate([plan[j] for j in range(3) if j != fold])
            assert_array_equal(calls[candidate * 3 + fold]["X"], X[:, train])


def test_irregular_cv_preserves_every_subject_and_relabels_folds(monkeypatch):
    calls = stub_cv(monkeypatch)
    values = np.array([10, 30, 20, 40, 11, 31, 21, 41, 32, 42], dtype=float)
    labels = np.array([10, 30, 20, 40, 10, 30, 20, 40, 30, 40])
    indices = np.array([1, 1, 1, 1, 2, 2, 3, 2, 3, 3])
    sb.sas_bifunc_cv(
        values,
        timeindex=indices,
        curve=labels,
        grid=np.arange(3),
        G_seq=[2],
        lambda_s_seq=[0.001],
        lambda_l_seq=[0.01],
        K_fold=2,
        fold_plan=[[0, 2], [1, 3]],
    )
    assert len(calls) == 2
    assert_array_equal(calls[0]["X"], [30, 31, 32, 40, 41, 42])
    assert_array_equal(calls[0]["curve"], [1, 1, 1, 2, 2, 2])
    assert_array_equal(calls[1]["X"], [10, 11, 20, 21])
    assert_array_equal(calls[1]["curve"], [1, 1, 2, 2])


def test_equal_counts_different_times_use_all_irregular_gcv_candidates(
    monkeypatch,
):
    lambdas = []
    q = 5

    class Smoother:
        def __init__(self, item):
            self.item = item

        def penalty_matrix(self):
            return np.eye(q)

        def smooth_basis(self, times, x):
            assert np.ndim(x) == 2 and x.shape[1] == 1
            lambdas.append(self.item["lambda"])
            return {
                "gcv": (np.log10(self.item["lambda"]) - 0.5) ** 2,
                "fd": {"coefs": np.full((q, 1), np.mean(x))},
            }

    monkeypatch.setattr(sm, "BsplineFunc", Smoother)
    monkeypatch.setattr(
        sm,
        "fdpar",
        lambda fdobj, Lfdobj, lambda_, penmat=None: {"lambda": lambda_},
    )
    data, grid = sm._sas_prepare_data(
        np.arange(10.0),
        timeindex=[1, 2, 3, 5, 6, 1, 2, 4, 5, 6],
        curve=[1] * 5 + [2] * 5,
        grid=np.linspace(0, 1, 6),
    )
    sm.sasfclust_init(data, pert=None, grid=grid, q=q, G=1, init_labels=[1, 1])
    expected = 10.0 ** np.arange(-3, 1.25, 0.25)
    assert_allclose(lambdas[:17], expected)
    assert_allclose(lambdas[18:35], expected)
    assert len(lambdas) == 36


def test_fixed_state_is_validated_and_copied():
    fixture = state(3)
    fixture["basis"] = sm.create_bspline_basis((0, 1), nbasis=5)
    copied = sb._sas_copy_init_state(
        fixture, fixture["data"], fixture["grid"], 3, 5
    )
    copied["parameters"]["mu"][0, 0] += 1
    assert copied["parameters"]["mu"][0, 0] != fixture["parameters"]["mu"][0, 0]
    fixture["AW_vec"] = fixture["AW_vec"][:-1]
    with pytest.raises(ValueError, match="AW_vec"):
        sb._sas_copy_init_state(fixture, fixture["data"], fixture["grid"], 3, 5)


def test_normal_solver_fallback_and_sparse_operator():
    A = np.array([[2.0, 0.2], [0.2, 1.0]])
    b = np.array([1.0, 2.0])
    assert_allclose(sm._sas_solve(A, b), np.linalg.solve(A, b), rtol=1e-13)
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert_allclose(sm._sas_solve(A, b), np.linalg.solve(A, b), rtol=1e-13)
    fixture = state(3)
    fixture["P_tot"] = sm._sas_pairwise_operators(3, 5)[1]
    result = sm.sasfclust_Mstep(
        deepcopy(fixture["parameters"]),
        fixture["data"],
        deepcopy(fixture["vars"]),
        fixture["S"],
        1e-7,
        False,
        0.03,
        0.07,
        fixture["W"],
        fixture["AW_vec"],
        fixture["P_tot"],
        {"eps_diff": 1e-6, "MAX_iter_LQA": 3, "eps_LQA": 0},
        0,
        None,
        "diagonal",
    )
    assert_allclose(result["mu"], read("G3_mstep_mu"), rtol=2e-11, atol=2e-11)


def test_single_member_clusters_keep_coefficient_means(monkeypatch):
    monkeypatch.setattr(
        sm, "batched_kmeans", lambda *a, **k: pytest.fail("fixed labels")
    )
    data, grid = sm._sas_prepare_data(read("X"), grid=read("grid").ravel())
    result = sm.sasfclust_init(
        data, pert=0.02, grid=grid, q=5, G=3, init_labels=[0, 1, 2]
    )
    B = result["FullS"]
    expected = np.linalg.solve(B.T @ B + 0.02 * np.eye(5), B.T @ read("X")).T
    assert_allclose(
        result["parameters"]["mu"], expected, rtol=2e-12, atol=2e-12
    )


def test_hierarchical_initialization_matches_r_partition():
    data, grid = sm._sas_prepare_data(read("init_X"), grid=read("grid").ravel())
    result = sm.sasfclust_init(
        data, pert=0.02, grid=grid, q=5, G=3, init="hierarchical"
    )
    labels = result["vars"]["piigivej"].argmax(axis=1)
    reference = read("G3_init_labels").ravel()
    assert_array_equal(
        labels[:, None] == labels, reference[:, None] == reference
    )


def test_missing_initialization_groups_fail_clearly(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        sm,
        "batched_kmeans",
        lambda *a, **k: SimpleNamespace(labels_=np.zeros(3, dtype=int)),
    )
    data, grid = sm._sas_prepare_data(read("X"), grid=read("grid").ravel())
    with pytest.raises(ValueError, match="nonempty"):
        sm.sasfclust_init(data, pert=0.02, grid=grid, q=5, G=2)


def test_fixed_state_public_api_bypasses_initialization(monkeypatch):
    fixture = state(3)
    fixture["basis"] = sm.create_bspline_basis((0, 1), nbasis=5)
    monkeypatch.setattr(
        sb,
        "sasfclust_init",
        lambda *a, **k: pytest.fail("state must bypass initialization"),
    )
    # Zero ECM iterations: this is an API/fixture contract check, not a fit.
    result = sb.sas_bifunc(
        read("X"), grid=fixture["grid"], q=5, G=3, init_state=fixture, maxit=0
    )
    assert_allclose(
        result["mod"]["parameters"]["mu"], fixture["parameters"]["mu"]
    )
    assert result["initialization_source"] == "state"
    assert set(result["timings"]) == {
        "initialization_seconds",
        "solver_seconds",
        "postprocess_seconds",
        "total_seconds",
    }


@pytest.mark.parametrize("scenario", ["regular_gcv", "irregular_gcv"])
def test_r_initialization_gcv_with_fixed_labels(scenario):
    data, grid = sm._sas_prepare_data(
        read(scenario + "_x").ravel(),
        timeindex=read(scenario + "_timeindex").ravel(),
        curve=read(scenario + "_curve").ravel(),
        grid=read("grid").ravel(),
    )
    result = sm.sasfclust_init(
        data,
        pert=None,
        grid=grid,
        q=5,
        G=3,
        gamma_ada=1,
        init_labels=read(scenario + "_labels").ravel(),
    )
    for name in ("mu", "Gamma", "pi", "sigma"):
        actual = np.asarray(result["parameters"][name])
        assert_allclose(
            actual,
            read(scenario + "_" + name).reshape(actual.shape),
            rtol=2e-8,
            atol=2e-8,
            err_msg=name,
        )
    assert_allclose(
        result["AW_vec"],
        read(scenario + "_AW_vec").ravel(),
        rtol=2e-8,
        atol=2e-8,
    )


def test_external_matrix_test_set_does_not_require_unused_folds(monkeypatch):
    calls = stub_cv(monkeypatch)
    monkeypatch.setattr(
        sb, "loglik", lambda **kwargs: np.array([np.sum(kwargs["X"]), 0.0])
    )
    result = sb.sas_bifunc_cv(
        read("X"),
        X_test=read("X")[:, :2],
        G_seq=[2],
        lambda_s_seq=[0.001],
        lambda_l_seq=[0.01],
    )
    assert len(calls) == 1
    assert result["timings"]["fit_count"] == 1


def test_extreme_residual_posterior_and_loglik_decimal_oracle():
    from decimal import Decimal, localcontext

    mu = np.array([[0.0], [0.0001], [-0.0001]])
    pi = np.array([0.2, 0.3, 0.5])
    p = {"mu": mu, "pi": pi, "Gamma": np.array([[0.5]]), "sigma": 0.5}
    data = {
        "x": np.array([10000.0]),
        "curve": np.array([1]),
        "timeindex": np.array([1]),
    }
    v = {
        "gamma": np.zeros((1, 3, 1)),
        "piigivej": np.ones((1, 3)) / 3,
        "gprod": np.zeros((1, 1)),
        "gcov": np.zeros((1, 1)),
    }
    with localcontext() as context:
        context.prec = 60
        weights = [
            Decimal(str(prior)).ln()
            - (Decimal("10000") - Decimal(str(mean))) ** 2 / 2
            for prior, mean in zip(pi, mu.ravel())
        ]
        maximum = max(weights)
        scaled = [(weight - maximum).exp() for weight in weights]
        total = sum(scaled)
        expected = np.array([float(value / total) for value in scaled])
        log_normalizer = (
            -Decimal("6.2831853071795864769252867665590057683943387987502").ln()
            / 2
        )
        expected_ll = float(log_normalizer + maximum + total.ln())
    actual = sm.get_Estep(p, data, deepcopy(v), np.ones((1, 1)), False, [1])[1][
        0
    ]
    assert_allclose(actual, expected, rtol=2e-8, atol=2e-9)
    assert np.argmax(actual) == 1
    assert_allclose(
        sm.loglik(p, data=data, vars_=v, FullS=np.ones((1, 1))),
        expected_ll,
        rtol=0,
        atol=2e-8,
    )
    predicted = sm.classify(
        {"parameters": p, "vars": v, "FullS": np.ones((1, 1))}, data_new=data
    )
    assert_allclose(predicted["po_pr"][0], expected, rtol=2e-8, atol=2e-9)
    hard = sm.get_Estep(p, data, deepcopy(v), np.ones((1, 1)), True, [1])[1][0]
    assert_array_equal(hard, [0, 1, 0])
    p["pi"] = np.array([0.0, 0.4, 0.6])
    assert (
        sm.get_Estep(p, data, deepcopy(v), np.ones((1, 1)), False, [1])[1][0, 0]
        == 0
    )
    p["pi"] = np.zeros(3)
    with pytest.raises(ValueError, match="Mixture weights"):
        sm.get_Estep(p, data, deepcopy(v), np.ones((1, 1)), False, [1])
    with pytest.raises(ValueError, match="finite mixture"):
        sm._sas_posterior(np.full(3, -np.inf))


@pytest.mark.parametrize(
    "field,value",
    [
        ("pi", [-0.1, 0.5, 0.6]),
        ("pi", [2.0, 1.0, 1.0]),
        ("posterior", np.ones((3, 3))),
        ("posterior", np.tile([-0.1, 0.4, 0.7], (3, 1))),
    ],
)
def test_invalid_initial_probabilities_are_rejected_without_fit(field, value):
    fixture = state(3)
    fixture["basis"] = sm.create_bspline_basis((0, 1), nbasis=5)
    if field == "pi":
        fixture["parameters"]["pi"] = np.asarray(value)
    else:
        fixture["vars"]["piigivej"] = np.asarray(value)
    with pytest.raises(ValueError, match=field):
        sb._sas_copy_init_state(fixture, fixture["data"], fixture["grid"], 3, 5)


@pytest.mark.parametrize("asymmetric", [True, False])
def test_invalid_initial_covariance_is_rejected_without_fit(asymmetric):
    fixture = state(3)
    fixture["basis"] = sm.create_bspline_basis((0, 1), nbasis=5)
    if asymmetric:
        fixture["parameters"]["Gamma"][0, 1] = 0.1
    else:
        fixture["parameters"]["Gamma"][0, 0] = -0.1
    with pytest.raises(ValueError, match="Gamma"):
        sb._sas_copy_init_state(fixture, fixture["data"], fixture["grid"], 3, 5)


def test_singular_positive_semidefinite_initial_covariance_is_allowed():
    fixture = state(3)
    fixture["basis"] = sm.create_bspline_basis((0, 1), nbasis=5)
    fixture["parameters"]["Gamma"][:] = 0
    sb._sas_copy_init_state(fixture, fixture["data"], fixture["grid"], 3, 5)
