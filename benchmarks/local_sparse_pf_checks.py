"""Small deterministic correctness fixtures, separate from production stopping rules."""

from itertools import combinations
import math

import numpy as np

from BiFuncLib.sparse_main_func import GetOptimalClusters, GetOptimalW, GetWCSS


def pf_linear_fixture():
    """An 18-variable PF beta subproblem, also constructed by the R fixture."""
    n = q = 3
    p = 2
    design = [
        [
            np.array([[1 + 0.1 * i, 0.2], [0.3, 1 + 0.1 * j], [0.5, 0.4]])
            for j in range(q)
        ]
        for i in range(n)
    ]
    responses = [
        [np.array([0.5 + i, -0.2 + j, 0.3 + i - j]) for j in range(q)]
        for i in range(n)
    ]
    index1 = np.array(list(combinations(range(n), 2)))
    index2 = np.array(list(combinations(range(q), 2)))
    shape = (p * q, len(index1))
    v1 = np.arange(np.prod(shape), dtype=float).reshape(shape) / 20 - 0.2
    v2 = np.arange(np.prod(shape), dtype=float).reshape(shape) / 30 + 0.1
    lambda1 = np.sin(np.arange(np.prod(shape))).reshape(shape) / 10
    lambda2 = np.cos(np.arange(np.prod(shape))).reshape(shape) / 10
    return {
        "n": n,
        "q": q,
        "p": p,
        "design": design,
        "responses": responses,
        "D": np.array([[1.0, -1.0], [-1.0, 1.0]]),
        "gamma1": 0.3,
        "theta": 1.2,
        "index1": index1,
        "index2": index2,
        "V1": v1,
        "V2": v2,
        "Lambda1": lambda1,
        "Lambda2": lambda2,
    }


def pf_incidence_system(fixture, uty):
    """Build the independent incidence-matrix expression of the PF quadratic."""
    n, q, p = (fixture[key] for key in ("n", "q", "p"))

    def incidence(size, index):
        matrix = np.zeros((len(index), size))
        matrix[np.arange(len(index)), index[:, 0]] = 1
        matrix[np.arange(len(index)), index[:, 1]] = -1
        return matrix

    a1 = np.kron(incidence(n, fixture["index1"]), np.eye(q * p))
    a2 = np.kron(np.eye(n), np.kron(incidence(q, fixture["index2"]), np.eye(p)))
    design = np.zeros((n * q * 3, n * q * p))
    for i in range(n):
        for j in range(q):
            cell = i * q + j
            design[cell * 3 : (cell + 1) * 3, cell * p : (cell + 1) * p] = (
                fixture["design"][i][j]
            )
    theta = fixture["theta"]
    matrix = (
        design.T @ design
        + fixture["gamma1"] * np.kron(np.eye(n * q), fixture["D"])
        + theta * (a1.T @ a1 + a2.T @ a2)
    )
    v1 = (fixture["V1"] + fixture["Lambda1"] / theta).T.ravel()
    v2 = (fixture["V2"] + fixture["Lambda2"] / theta).reshape(n, p, -1)
    v2 = v2.transpose(0, 2, 1).ravel()
    rhs = uty + theta * a1.T @ v1 + theta * a2.T @ v2
    return matrix, rhs


def sparse_fixed_updates(
    data, x, K, m, initial_clusters, updates, cluster_update=None
):
    """Execute an explicit update budget without changing the public solver.

    Supply the same initial labels and deterministic cluster_update in both
    languages for an algebra comparison. Native KMeans updates still have
    different RNG/algorithm semantics. This function never interprets a fixed
    update count as convergence and does not emulate the R stopping-variable bug.
    """
    if not isinstance(updates, int) or updates < 1:
        raise ValueError("updates must be a positive integer")
    data = np.asarray(data)
    x = np.asarray(x)
    clusters = np.asarray(initial_clusters).copy()
    if data.ndim != 2 or data.shape != (len(clusters), len(x)):
        raise ValueError("data, grid, and initial cluster dimensions differ")
    domain = x[-1] - x[0]
    if not 0 < m < domain:
        raise ValueError("this comparison fixture requires 0 < m < domain")
    index = math.ceil(len(x) * m / domain) - 1
    between = GetWCSS(data, clusters)["bcss.perfeature"]
    if cluster_update is None:
        cluster_update = lambda values, weights: GetOptimalClusters(
            values, K, weights
        )
    for _ in range(updates):
        weights = GetOptimalW(between, np.sort(between)[index])
        clusters = np.asarray(cluster_update(data, weights)).copy()
        if clusters.shape != (data.shape[0],):
            raise ValueError(
                "cluster_update returned an incompatible label vector"
            )
        between = GetWCSS(data, clusters)["bcss.perfeature"]
    return {
        "w": weights,
        "cluster": clusters,
        "obj": float(np.sum(weights * between)),
        "updates": updates,
    }
