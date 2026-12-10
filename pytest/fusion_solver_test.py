"""The structured solver must solve the same dense SPD system."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from BiFuncLib._fusion_solver import CompleteGraphSolver


@pytest.mark.parametrize("n,q,p", [(4, 3, 3), (2, 5, 4), (1, 3, 2), (3, 1, 2)])
def test_complete_graph_solution_matches_dense_reference(n, q, p):
    random = np.random.RandomState(46)
    design = random.normal(size=(p + 3, p))
    gram = design.T @ design
    penalty = np.diag(np.arange(p, dtype=float))
    gamma1, theta = 0.07, 1.2
    base = gram + gamma1 * penalty
    matrix = (
        np.kron(np.eye(n * q), base)
        + theta * np.kron(n * np.eye(n) - np.ones((n, n)), np.eye(q * p))
        + theta
        * np.kron(
            np.eye(n), np.kron(q * np.eye(q) - np.ones((q, q)), np.eye(p))
        )
    )
    rhs = random.normal(size=n * q * p)
    solver = CompleteGraphSolver(gram, penalty, n, q, gamma1, theta)
    result = solver.solve(rhs)
    assert_allclose(
        result, np.linalg.solve(matrix, rhs), rtol=1e-12, atol=1e-13
    )
    assert_allclose(
        solver.matvec(result), matrix @ result, rtol=1e-12, atol=1e-13
    )
    assert_allclose(matrix @ result, rhs, rtol=1e-12, atol=1e-13)
