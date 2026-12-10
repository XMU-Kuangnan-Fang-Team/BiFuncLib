"""Tiny numerical references; no replication, CV, permutations, or timing runs."""

import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import BiFuncLib.local_main_func as local
import BiFuncLib.pf_main_func as pf
import BiFuncLib.sparse_main_func as sparse
from BiFuncLib.sparse_bifunc import sparse_bifunc

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "local_sparse_pf_checks", ROOT / "benchmarks" / "local_sparse_pf_checks.py"
)
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)
REFERENCE = json.loads(
    (
        Path(__file__).parent / "fixtures" / "r_kernel_reference_120.json"
    ).read_text()
)


class LocalSparsePFCorrectness(unittest.TestCase):
    def test_pf_dual_diagnostics_match_independent_stationarity(self):
        from itertools import combinations

        case = checks.pf_linear_fixture()
        n, q, p = 3, 2, 2
        dimension = n * q * p
        design = [subject[:q] for subject in case["design"]]
        responses = [subject[:q] for subject in case["responses"]]
        pairs1 = list(combinations(range(n), 2))
        pairs2 = list(combinations(range(q), 2))
        incidence1 = np.zeros((len(pairs1), n))
        incidence2 = np.zeros((len(pairs2), q))
        for edge, (first, second) in enumerate(pairs1):
            incidence1[edge, first], incidence1[edge, second] = 1, -1
        for edge, (first, second) in enumerate(pairs2):
            incidence2[edge, first], incidence2[edge, second] = 1, -1
        a1 = np.kron(incidence1, np.eye(q * p))
        a2 = np.kron(np.eye(n), np.kron(incidence2, np.eye(p)))
        base = np.zeros((dimension, dimension))
        uty = []
        for i in range(n):
            for j in range(q):
                cell = slice((i * q + j) * p, (i * q + j + 1) * p)
                base[cell, cell] = (
                    design[i][j].T @ design[i][j] + 0.3 * case["D"]
                )
                uty.extend(design[i][j].T @ responses[i][j])
        initial = pf.beta_ini_cal(design, responses, case["D"], n, q, p, 0.3)
        eps_abs, eps_rel = 1e-6, 1e-4

        def exact_tiny_solve(matrix, rhs, **kwargs):
            return np.linalg.solve(matrix.toarray(), rhs), 0

        for theta in (1.0, 2.4):
            with self.subTest(theta=theta):
                system = pf.inv_uty_cal(
                    design, responses, case["D"], n, q, p, 0.3, theta
                )
                with patch.object(pf, "cg", side_effect=exact_tiny_solve):
                    result = pf.biclustr_admm(
                        system,
                        design,
                        responses,
                        case["D"],
                        initial,
                        n,
                        q,
                        p,
                        0.3,
                        3.0,
                        theta,
                        3,
                        1,
                        eps_abs,
                        eps_rel,
                    )
                beta = np.asarray(result["Beta"]).ravel()
                v1 = result["V1"].ravel(order="F")
                v2 = (
                    result["V2"]
                    .reshape(n, p, len(pairs2))
                    .transpose(0, 2, 1)
                    .ravel()
                )
                lambda1 = result["Lambda1"].ravel(order="F")
                lambda2 = (
                    result["Lambda2"]
                    .reshape(n, p, len(pairs2))
                    .transpose(0, 2, 1)
                    .ravel()
                )
                dual1 = theta * a1.T @ (v1 - a1 @ initial)
                dual2 = theta * a2.T @ (v2 - a2 @ initial)
                diagnostics = result["diagnostics"]
                self.assertGreater(np.linalg.norm(dual1), 1e-3)
                self.assertGreater(np.linalg.norm(dual2), 1e-3)
                for side, dual, operator, values, multiplier in (
                    ("1", dual1, a1, v1, lambda1),
                    ("2", dual2, a2, v2, lambda2),
                ):
                    self.assertAlmostEqual(
                        diagnostics["dual_residual_" + side],
                        np.linalg.norm(dual),
                        places=12,
                    )
                    self.assertAlmostEqual(
                        diagnostics["dual_tolerance_" + side],
                        np.sqrt(dimension) * eps_abs
                        + eps_rel * np.linalg.norm(operator.T @ multiplier),
                        places=12,
                    )
                    self.assertAlmostEqual(
                        diagnostics["primal_residual_" + side],
                        np.linalg.norm(operator @ beta - values),
                        places=12,
                    )
                actual_stationarity = (
                    base @ beta
                    - np.asarray(uty)
                    - a1.T @ lambda1
                    - a2.T @ lambda2
                )
                np.testing.assert_allclose(
                    actual_stationarity, -dual1 - dual2, rtol=1e-12, atol=1e-12
                )

    def test_local_initialization_preserves_25_restarts_and_rng(self):
        from sklearn.cluster import KMeans
        import inspect

        points = np.array(
            [
                [0.0, 0.0],
                [0.1, 0.2],
                [0.2, 0.1],
                [3.0, 4.0],
                [3.2, 4.1],
                [2.9, 4.2],
            ]
        )
        times = [np.array([0.0, 1.0])] * len(points)
        self.assertEqual(
            inspect.signature(local.generate_inicoef)
            .parameters["rep_num"]
            .default,
            100,
        )

        def initialize(clusterer):
            np.random.seed(17)
            with patch.object(
                local, "create_bspline_basis", return_value={}
            ), patch.object(
                local, "eval_basis", return_value=np.eye(2)
            ), patch.object(
                local.BsplineFunc,
                "penalty_matrix",
                return_value=np.zeros((2, 2)),
            ), patch.object(
                local, "batched_kmeans", side_effect=clusterer
            ) as fitted:
                result = local.generate_inicoef(
                    points, times, nknots=0, order=2, K0=2, rep_num=2
                )
            self.assertEqual(fitted.call_count, 2)
            for call in fitted.call_args_list:
                self.assertEqual(call.kwargs["n_init"], 25)
            return result, np.random.get_state()

        fast, fast_state = initialize(local.batched_kmeans)
        reference, reference_state = initialize(
            lambda X, K, n_init: KMeans(n_clusters=K, n_init=n_init).fit(X)
        )
        np.testing.assert_array_equal(fast["Beta_ini"], reference["Beta_ini"])
        np.testing.assert_allclose(
            fast["Alpha_ini"], reference["Alpha_ini"], rtol=1e-13, atol=1e-13
        )
        for actual, expected in zip(fast_state, reference_state):
            np.testing.assert_array_equal(actual, expected)

    def test_pf_failed_cg_does_not_return_a_solution(self):
        case = checks.pf_linear_fixture()
        with patch.object(pf, "cg", return_value=(np.zeros(18), 1000)):
            with self.assertRaisesRegex(RuntimeError, "CG info=1000"):
                pf.update_beta(
                    np.eye(18),
                    np.ones(18),
                    case["index1"],
                    case["index2"],
                    case["V1"],
                    case["V2"],
                    case["Lambda1"],
                    case["Lambda2"],
                    case["n"],
                    case["q"],
                    case["p"],
                    case["theta"],
                )

    def test_pf_zero_mcp_groups_are_finite(self):
        zeros = np.zeros((4, 3), dtype=np.float32)
        for gamma in (0.0, 0.4):
            values = pf._mcp_pair_update(zeros, zeros, gamma, 1.2, 3)
            self.assertTrue(np.isfinite(values).all())
            np.testing.assert_array_equal(values, zeros)
            self.assertEqual(values.dtype, np.dtype(float))

    def test_pf_uniform_gram_fast_path_matches_dense(self):
        case = checks.pf_linear_fixture()
        design = [[case["design"][0][0] for _ in range(3)] for _ in range(3)]
        system = pf.inv_uty_cal(
            design, case["responses"], case["D"], 3, 3, 2, 0.3, 1.2
        )
        self.assertEqual(set(system), {"matrix", "UTY"})
        self.assertIsNotNone(
            getattr(system["matrix"], "_bifunclib_solver", None)
        )
        changed = dict(case, design=design)
        matrix, rhs = checks.pf_incidence_system(changed, system["UTY"])
        result = pf._update_beta_with_edges(
            system["matrix"],
            system["UTY"],
            pf._pair_incidence(case["index1"], 3),
            pf._pair_incidence(case["index2"], 3),
            case["V1"],
            case["V2"],
            case["Lambda1"],
            case["Lambda2"],
            3,
            3,
            2,
            1.2,
            system["matrix"]._bifunclib_solver,
        )
        np.testing.assert_allclose(
            result, np.linalg.solve(matrix, rhs), rtol=2e-13, atol=2e-13
        )
        self.assertLess(
            np.linalg.norm(matrix @ result - rhs) / np.linalg.norm(rhs), 1e-13
        )

    def test_pf_modified_public_matrix_cannot_use_stale_structured_solver(self):
        case = checks.pf_linear_fixture()
        design = [[case["design"][0][0] for _ in range(3)] for _ in range(3)]
        system = pf.inv_uty_cal(
            design, case["responses"], case["D"], 3, 3, 2, 0.3, 1.2
        )
        cached = system["matrix"]._bifunclib_solver
        system["matrix"].data *= 1.1
        initial = pf.beta_ini_cal(
            design, case["responses"], case["D"], 3, 3, 2, 0.3
        )
        original_cg = pf.cg
        with patch.object(
            cached, "solve", side_effect=AssertionError("stale solver used")
        ), patch.object(pf, "cg", wraps=original_cg) as iterative:
            result = pf.biclustr_admm(
                system,
                design,
                case["responses"],
                case["D"],
                initial,
                3,
                3,
                2,
                0.3,
                3,
                1.2,
                3,
                1,
                1e-12,
                1e-12,
            )
        self.assertEqual(iterative.call_count, 1)
        matrix, rhs = iterative.call_args.args[:2]
        beta = np.asarray(result["Beta"]).ravel()
        residual = np.linalg.norm(matrix @ beta - rhs)
        self.assertLessEqual(residual, 1.01e-6 * np.linalg.norm(rhs))

    def test_pf_three_iterations_match_original_r_states(self):
        case = checks.pf_linear_fixture()
        system = pf.inv_uty_cal(
            case["design"], case["responses"], case["D"], 3, 3, 2, 0.3, 1.2
        )
        initial = pf.beta_ini_cal(
            case["design"], case["responses"], case["D"], 3, 3, 2, 0.3
        )
        result = pf.biclustr_admm(
            system,
            case["design"],
            case["responses"],
            case["D"],
            initial,
            3,
            3,
            2,
            0.3,
            3,
            1.2,
            3,
            3,
            1e-12,
            1e-12,
        )
        self.assertEqual(result["iter"] - 1, REFERENCE["pf_state_iterations"])
        np.testing.assert_allclose(
            np.asarray(result["Beta"]).ravel(),
            REFERENCE["pf_state_beta"],
            rtol=3e-6,
            atol=3e-6,
        )
        for name in ("V1", "V2", "Lambda1", "Lambda2"):
            np.testing.assert_allclose(
                result[name].ravel(order="F"),
                REFERENCE["pf_state_" + name],
                rtol=3e-6,
                atol=3e-6,
            )

    def test_pf_tight_outer_tolerance_does_not_require_cg_dense_iteration_identity(
        self,
    ):
        case = checks.pf_linear_fixture()
        system = pf.inv_uty_cal(
            case["design"], case["responses"], case["D"], 3, 3, 2, 0.3, 1.2
        )
        initial = pf.beta_ini_cal(
            case["design"], case["responses"], case["D"], 3, 3, 2, 0.3
        )
        original_cg = pf.cg
        recorded = []

        def capture(matrix, rhs, **kwargs):
            beta, info = original_cg(matrix, rhs, **kwargs)
            recorded.append((matrix.copy(), rhs.copy(), beta.copy(), info))
            return beta, info

        with patch.object(pf, "cg", capture):
            result = pf.biclustr_admm(
                system,
                case["design"],
                case["responses"],
                case["D"],
                initial,
                3,
                3,
                2,
                0.3,
                0.4,
                1.2,
                3,
                3,
                1e-12,
                1e-12,
            )
        self.assertEqual(REFERENCE["pf_weak_state_iterations"], 1)
        self.assertLessEqual(result["iter"] - 1, 3)
        for matrix, rhs, beta, info in recorded:
            self.assertEqual(info, 0)
            dense = matrix.toarray()
            residual = np.linalg.norm(dense @ beta - rhs)
            self.assertLessEqual(residual, 1.01e-6 * np.linalg.norm(rhs))
            bound = residual / np.linalg.eigvalsh(dense)[0]
            self.assertLessEqual(
                np.linalg.norm(beta - np.linalg.solve(dense, rhs)),
                bound * 1.00001 + 1e-12,
            )
        np.testing.assert_allclose(
            np.asarray(result["Beta"]).ravel(),
            REFERENCE["pf_weak_state_beta"],
            rtol=2e-5,
            atol=2e-5,
        )

    def test_pf_global_frobenius_tolerance_not_maximum_pair_norm(self):
        beta = np.array([[0.0, 3.0, 6.0], [0.0, 4.0, 8.0]])
        index = np.array([[0, 1], [0, 2], [1, 2]])
        values = np.array([[-1.5, -3.0, -1.5], [-2.0, -4.0, -2.0]])
        residual, tolerance = pf._primal_residual_tolerance(
            beta, values, index, 0.01, 0.2
        )
        self.assertAlmostEqual(residual, np.sqrt(37.5), places=13)
        self.assertAlmostEqual(
            tolerance, np.sqrt(6) * 0.01 + 0.2 * np.sqrt(150), places=13
        )
        old_max_pair_tolerance = np.sqrt(6) * 0.01 + 0.2 * 10
        self.assertGreater(tolerance, old_max_pair_tolerance)

    def test_pf_beta_quadratic_matches_dense_and_original_r(self):
        case = checks.pf_linear_fixture()
        system = pf.inv_uty_cal(
            case["design"],
            case["responses"],
            case["D"],
            case["n"],
            case["q"],
            case["p"],
            case["gamma1"],
            case["theta"],
        )
        matrix, rhs = checks.pf_incidence_system(case, system["UTY"])
        np.testing.assert_allclose(
            system["matrix"].toarray(), matrix, rtol=0, atol=2e-15
        )
        direct = np.linalg.solve(matrix, rhs)
        np.testing.assert_allclose(
            direct, REFERENCE["pf_beta"], rtol=2e-13, atol=2e-13
        )
        exits = []
        original_cg = pf.cg

        def captured_cg(*args, **kwargs):
            result, info = original_cg(*args, **kwargs)
            exits.append(info)
            return result, info

        with patch.object(pf, "cg", captured_cg):
            beta = pf.update_beta(
                system["matrix"],
                system["UTY"],
                case["index1"],
                case["index2"],
                case["V1"],
                case["V2"],
                case["Lambda1"],
                case["Lambda2"],
                case["n"],
                case["q"],
                case["p"],
                case["theta"],
            )
        self.assertEqual(exits, [0])
        residual = np.linalg.norm(matrix @ beta - rhs)
        self.assertLessEqual(residual, 1.01e-6 * np.linalg.norm(rhs))
        eigenvalues = np.linalg.eigvalsh(matrix)
        forward_bound = residual / eigenvalues[0]
        self.assertLessEqual(
            np.linalg.norm(beta - direct), forward_bound * 1.00001 + 1e-12
        )
        objective = lambda value: 0.5 * value @ matrix @ value - rhs @ value
        self.assertLessEqual(
            abs(objective(beta) - objective(direct)),
            0.5 * eigenvalues[-1] * forward_bound**2 + 1e-11,
        )

    def test_local_beta_step_matches_original_r_kernel(self):
        grams = [
            np.array([[2.0, 0.1], [0.1, 1.1]]),
            np.array([[1.7, 0.3], [0.3, 2.0]]),
        ]
        zty = [np.array([0.2, -0.1]), np.array([0.5, 0.4])]
        result = local.update_Beta(
            zty,
            grams,
            np.array([[0.5, 1.0], [-0.2, 0.7]]),
            np.array([[0.0, 1.5], [0.0, 1.2]]),
            np.array([[1.0, -1.0], [-1.0, 1.0]]),
            3,
            0.2,
            0.3,
            0.1,
            1,
            1,
        )
        expected = np.asarray(REFERENCE["local_beta_column_major"]).reshape(
            2, 2, order="F"
        )
        np.testing.assert_allclose(result, expected, rtol=2e-13, atol=2e-13)

    def test_sparse_fixed_workload_does_not_replace_production_convergence(
        self,
    ):
        data = np.array(
            [
                [0, 0, 0, 0],
                [0.1, 0.2, 0, 0.3],
                [0.2, 0.1, 0.1, 0.2],
                [2, 4, 1, 3],
                [2.1, 4.1, 1.2, 3.1],
                [1.9, 3.9, 0.9, 2.9],
            ]
        )
        grid = np.linspace(0, 1, 4)
        labels = np.array([0, 0, 0, 1, 1, 1])
        calls = []

        def stable_update(values, weights):
            calls.append(1)
            return labels

        fixed = checks.sparse_fixed_updates(
            data, grid, 2, 0.5, labels, 7, stable_update
        )
        self.assertEqual(len(calls), REFERENCE["sparse_fixed_updates"])
        np.testing.assert_allclose(
            fixed["w"], REFERENCE["sparse_weights"], rtol=2e-13, atol=2e-13
        )
        self.assertAlmostEqual(
            fixed["obj"], REFERENCE["sparse_objective"], places=11
        )

        class StableKMeans:
            def __init__(self, *args, **kwargs):
                pass

            def fit_predict(self, values):
                return labels.copy()

        with patch.object(sparse, "KMeans", StableKMeans):
            converged = sparse.FKMSparseClustering(
                data, grid, 2, 0.5, maxiter=50
            )
        self.assertLess(converged["iteration"], 7)
        np.testing.assert_allclose(converged["w"], fixed["w"], rtol=0, atol=0)
        self.assertAlmostEqual(converged["obj"], fixed["obj"], places=12)

    def test_sparse_best_objective_belongs_to_selected_result(self):
        objectives = {2: 5.0, 3: 2.0, 4: 7.0}

        def fixed_fit(data, x, k, *args, **kwargs):
            return {"obj": objectives[k], "cluster": np.array([0, 0, 1, 1])}

        with patch(
            "BiFuncLib.sparse_bifunc.FKMSparseClustering_permute",
            return_value={"m": 0.3, "GAP": 1.0},
        ), patch("BiFuncLib.sparse_bifunc.FKMSparseClustering", fixed_fit):
            result = sparse_bifunc(
                np.zeros((4, 4)), np.linspace(0, 1, 4), [2, 3, 4]
            )
        self.assertEqual(result["best_K"], 3)
        self.assertEqual(
            result["best_obj"], result["best_result"]["result"]["obj"]
        )
        self.assertEqual(result["best_obj"], 2.0)


if __name__ == "__main__":
    unittest.main()
