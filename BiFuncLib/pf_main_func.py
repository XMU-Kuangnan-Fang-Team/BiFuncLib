import numpy as np
import hashlib
from scipy.sparse import block_diag as sparse_block_diag
from scipy.sparse import kron, eye, csr_matrix
from scipy.sparse.linalg import cg
from itertools import combinations

from BiFuncLib._fusion_solver import CompleteGraphSolver


def _csr_signature(matrix):
    digest = hashlib.sha256()
    digest.update(np.asarray(matrix.shape, dtype=np.int64).tobytes())
    for values in (matrix.data, matrix.indices, matrix.indptr):
        digest.update(values.dtype.str.encode("ascii"))
        digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
        digest.update(values.tobytes())
    return digest.digest()


# Generate the initial values of Beta
def beta_ini_cal(oridata_list, Y_list, D_d, n, q, p, gamma1):
    Beta_list = []
    for i in range(n):
        Beta_i = []
        for j in range(q):
            data_ij = np.array(oridata_list[i][j])
            Y_ij = np.array(Y_list[i][j])
            Beta_ij = np.linalg.solve(
                data_ij.T @ data_ij + gamma1 * D_d, data_ij.T @ Y_ij
            )
            Beta_i.append(Beta_ij)
        Beta_list.append(np.concatenate(Beta_i))
    Beta_vec = np.concatenate(Beta_list)
    return Beta_vec


# Generate the inverse part of the solution to Beta
def inv_uty_cal(oridata_list, Y_list, D_d, n, q, p, gamma1, theta):
    UTU_list = []
    UTY_list = []
    for i in range(n):
        for j in range(q):
            UTU_list.append(np.dot(oridata_list[i][j].T, oridata_list[i][j]))
            UTY_list.append(np.dot(oridata_list[i][j].T, Y_list[i][j]))
    # Use sparse block diagonal matrix
    UTU_mat = sparse_block_diag(UTU_list, format="csr")
    UTY_vec = np.concatenate([arr.flatten() for arr in UTY_list])
    diagM = kron(eye(n * q), csr_matrix(D_d), format="csr")
    term1 = csr_matrix(n * np.eye(n) - np.ones((n, n)))
    A1TA1 = kron(term1, eye(p * q), format="csr")
    term2 = csr_matrix(q * np.eye(q) - np.ones((q, q)))
    A2TA2 = kron(eye(n), kron(term2, eye(p), format="csr"), format="csr")
    matrix = UTU_mat + gamma1 * diagM + theta * A1TA1 + theta * A2TA2
    # Keep the public sparse matrix and return keys. The exact small-system
    # shortcut is valid only when every curve has the identical Gram matrix.
    if all(np.array_equal(UTU_list[0], gram) for gram in UTU_list[1:]):
        try:
            matrix._bifunclib_solver = CompleteGraphSolver(
                UTU_list[0], D_d, n, q, gamma1, theta
            )
            matrix._bifunclib_signature = _csr_signature(matrix)
        except np.linalg.LinAlgError:
            pass

    return {"matrix": matrix, "UTY": UTY_vec}


def _pair_incidence(index, size):
    edges = np.arange(len(index))
    return csr_matrix(
        (
            np.r_[np.ones(len(index)), -np.ones(len(index))],
            (np.r_[index[:, 0], index[:, 1]], np.r_[edges, edges]),
        ),
        shape=(size, len(index)),
    )


def _row_adjoint(values, incidence):
    return (incidence @ values.T).ravel()


def _column_adjoint(values, incidence, n, p):
    return (
        (incidence @ values.T)
        .reshape(incidence.shape[0], n, p)
        .transpose(1, 0, 2)
        .ravel()
    )


def _update_beta_with_edges(
    inv,
    UTY,
    row_edges,
    col_edges,
    V1,
    V2,
    Lambda1,
    Lambda2,
    n,
    q,
    p,
    theta,
    solver=None,
):
    rhs = (
        UTY
        + theta * _row_adjoint(V1 + Lambda1 / theta, row_edges)
        + theta * _column_adjoint(V2 + Lambda2 / theta, col_edges, n, p)
    )
    if solver is not None:
        return solver.solve(rhs)
    beta, exit_code = cg(inv, rhs, rtol=1e-6, maxiter=1000)
    if exit_code != 0:
        raise RuntimeError(
            f"PF beta linear solve did not converge (CG info={exit_code})"
        )
    return beta


# Public helper retains arbitrary supplied pair ordering and matrix semantics.
def update_beta(
    inv, UTY, index1, index2, V1, V2, Lambda1, Lambda2, n, q, p, theta
):
    return _update_beta_with_edges(
        inv,
        UTY,
        _pair_incidence(index1, n),
        _pair_incidence(index2, q),
        V1,
        V2,
        Lambda1,
        Lambda2,
        n,
        q,
        p,
        theta,
    )


def _mcp_pair_update(differences, multipliers, gamma, theta, tau):
    values = np.asarray(differences - multipliers / theta, dtype=float)
    norms = np.linalg.norm(values, axis=0)
    scale = np.ones_like(norms)
    shrink = norms < tau * gamma
    ratios = np.full(np.count_nonzero(shrink), np.inf)
    np.divide(gamma / theta, norms[shrink], out=ratios, where=norms[shrink] > 0)
    scale[shrink] = tau * theta / (tau * theta - 1) * np.maximum(0, 1 - ratios)
    return values * scale


def update_v1(Beta, Lambda1, index1, p, q, n, tau, theta, gamma2):
    Beta_mat = Beta.reshape((n, p * q)).T
    differences = Beta_mat[:, index1[:, 0]] - Beta_mat[:, index1[:, 1]]
    return _mcp_pair_update(differences, Lambda1, gamma2, theta, tau)


def update_v2(Beta, Lambda2, index2, p, q, n, tau, theta, gamma2):
    Beta_newmat = Beta.reshape(n, q, p).transpose(0, 2, 1).reshape(n * p, q)
    differences = Beta_newmat[:, index2[:, 0]] - Beta_newmat[:, index2[:, 1]]
    return _mcp_pair_update(
        differences, Lambda2, np.sqrt(n / q) * gamma2, theta, tau
    )


def update_Lambda1(Beta, V1, Lambda1_old, index1, theta, p, q, n):
    Beta_mat = Beta.reshape((n, p * q)).T
    m1 = index1.shape[0]
    Lambda1 = np.zeros((p * q, m1))
    # Vectorized computation
    diff = Beta_mat[:, index1[:, 0]] - Beta_mat[:, index1[:, 1]]
    Lambda1 = Lambda1_old + theta * (V1 - diff)
    return Lambda1


def update_Lambda2(Beta, V2, Lambda2_old, index2, theta, p, q, n):
    Beta_newmat = Beta.reshape(n, q, p).transpose(0, 2, 1).reshape(n * p, q)
    m2 = index2.shape[0]
    Lambda2 = np.zeros((p * n, m2))
    # Vectorized computation
    diff = Beta_newmat[:, index2[:, 0]] - Beta_newmat[:, index2[:, 1]]
    Lambda2 = Lambda2_old + theta * (V2 - diff)
    return Lambda2


def _primal_residual_tolerance(beta_matrix, values, index, eps_abs, eps_rel):
    """ADMM residual and tolerance use the complete pairwise Frobenius norms."""
    differences = beta_matrix[:, index[:, 0]] - beta_matrix[:, index[:, 1]]
    residual = np.linalg.norm(differences - values)
    tolerance = np.sqrt(values.size) * eps_abs + eps_rel * max(
        np.linalg.norm(differences), np.linalg.norm(values)
    )
    return residual, tolerance


# Main ADMM function
def biclustr_admm(
    inv_UTY_result,
    oridata_list,
    Y_list,
    D_d,
    Beta_ini,
    n,
    q,
    p,
    gamma1,
    gamma2,
    theta,
    tau,
    max_iter,
    eps_abs,
    eps_rel,
):
    index1 = np.array(list(combinations(range(n), 2)))
    index2 = np.array(list(combinations(range(q), 2)))
    m1, m2 = index1.shape[0], index2.shape[0]
    row_edges = _pair_incidence(index1, n)
    col_edges = _pair_incidence(index2, q)

    # Parameters initialization
    Beta_old = Beta_ini.copy()
    Beta_old_mat1 = Beta_old.reshape(n, p * q).T
    Beta_old_mat2 = (
        Beta_old.reshape(n, q, p).transpose(0, 2, 1).reshape(n * p, q)
    )
    V1_old = Beta_old_mat1[:, index1[:, 0]] - Beta_old_mat1[:, index1[:, 1]]
    V2_old = Beta_old_mat2[:, index2[:, 0]] - Beta_old_mat2[:, index2[:, 1]]
    Lambda1_old = np.zeros((p * q, m1))
    Lambda2_old = np.zeros((p * n, m2))

    # Get matrix and RHS from inv_UTY_result (now contains matrix instead of inverse)
    matrix = inv_UTY_result["matrix"]
    UTY = inv_UTY_result["UTY"]
    solver = getattr(matrix, "_bifunclib_solver", None)
    if solver is not None and (
        (solver.n, solver.q, solver.p) != (n, q, p)
        or getattr(matrix, "_bifunclib_signature", None)
        != _csr_signature(matrix)
    ):
        solver = None

    iters = 1
    stop_con = True

    # Iteration
    while stop_con and iters <= max_iter:
        Beta_new = _update_beta_with_edges(
            matrix,  # Pass matrix instead of inv
            UTY,
            row_edges,
            col_edges,
            V1_old,
            V2_old,
            Lambda1_old,
            Lambda2_old,
            n,
            q,
            p,
            theta,
            solver,
        )
        V1_new = update_v1(
            Beta_new, Lambda1_old, index1, p, q, n, tau, theta, gamma2
        )
        V2_new = update_v2(
            Beta_new, Lambda2_old, index2, p, q, n, tau, theta, gamma2 * 0.5
        )
        Lambda1_new = update_Lambda1(
            Beta_new, V1_new, Lambda1_old, index1, theta, p, q, n
        )
        Lambda2_new = update_Lambda2(
            Beta_new, V2_new, Lambda2_old, index2, theta, p, q, n
        )

        Beta_new_mat1 = Beta_new.reshape(n, p * q).T
        Beta_new_mat2 = (
            Beta_new.reshape(n, q, p).transpose(0, 2, 1).reshape(n * p, q)
        )

        # Pairwise arrays have the same size as V1/V2, never a dense nqp system.
        pri_resi1, pri_tol1 = _primal_residual_tolerance(
            Beta_new_mat1, V1_new, index1, eps_abs, eps_rel
        )
        pri_resi2, pri_tol2 = _primal_residual_tolerance(
            Beta_new_mat2, V2_new, index2, eps_abs, eps_rel
        )

        dual_resi1 = theta * np.linalg.norm(
            _row_adjoint(V1_new - V1_old, row_edges)
        )
        dual_tol1 = np.sqrt(n * p * q) * eps_abs + eps_rel * np.linalg.norm(
            _row_adjoint(Lambda1_new, row_edges)
        )
        dual_resi2 = theta * np.linalg.norm(
            _column_adjoint(V2_new - V2_old, col_edges, n, p)
        )
        dual_tol2 = np.sqrt(n * p * q) * eps_abs + eps_rel * np.linalg.norm(
            _column_adjoint(Lambda2_new, col_edges, n, p)
        )

        stop_con = (
            (pri_resi1 > pri_tol1)
            or (pri_resi2 > pri_tol2)
            or (dual_resi1 > dual_tol1)
            or (dual_resi2 > dual_tol2)
        )

        # Update parameters
        iters += 1
        Beta_old, V1_old, V2_old, Lambda1_old, Lambda2_old = (
            Beta_new,
            V1_new,
            V2_new,
            Lambda1_new,
            Lambda2_new,
        )

    # Return parameters
    Beta_list_1 = [Beta_new[i * p * q : (i + 1) * p * q] for i in range(n)]
    Beta_list = [
        [Beta_list_1[i][j * p : (j + 1) * p] for j in range(q)]
        for i in range(n)
    ]
    return {
        "sample number": n,
        "feature number": q,
        "Beta": Beta_list,
        "V1": V1_new,
        "V2": V2_new,
        "Lambda1": Lambda1_new,
        "Lambda2": Lambda2_new,
        "iter": iters,
        "diagnostics": {
            "converged": not stop_con,
            "iterations": iters - 1,
            "linear_solver": "complete_graph" if solver is not None else "cg",
            "primal_residual_1": pri_resi1,
            "primal_tolerance_1": pri_tol1,
            "primal_residual_2": pri_resi2,
            "primal_tolerance_2": pri_tol2,
            "dual_residual_1": dual_resi1,
            "dual_tolerance_1": dual_tol1,
            "dual_residual_2": dual_resi2,
            "dual_tolerance_2": dual_tol2,
        },
    }
