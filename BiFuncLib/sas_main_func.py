import numpy as np
from itertools import combinations
from GENetLib.fda_func import create_bspline_basis, eval_basis, fdpar
from sklearn.mixture import GaussianMixture
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.sparse import csr_matrix
from scipy.linalg import cho_factor, cho_solve, solve as scipy_solve
from scipy.special import logsumexp

from GENetLib.BsplineFunc import BsplineFunc
from BiFuncLib._kmeans import batched_kmeans


def _sas_pairwise_operators(G, q):
    """Return R's pair order and coefficient-major fusion operator."""
    if G == 1:
        return np.eye(q), np.eye(q)
    pairs = list(combinations(range(G), 2))
    P = np.zeros((len(pairs), G))
    for row, (left, right) in enumerate(pairs):
        P[row, left], P[row, right] = 1, -1
    P_tot = np.hstack(
        [np.kron(np.eye(q), P[:, group, None]) for group in range(G)]
    )
    return P, csr_matrix(P_tot)


def _sas_solve(matrix, rhs):
    """Solve the LQA normal system without forming its dense inverse."""
    try:
        return scipy_solve(matrix, rhs, assume_a="pos", check_finite=False)
    except np.linalg.LinAlgError:
        return scipy_solve(matrix, rhs, assume_a="gen", check_finite=False)


def _sas_log_prior(pi):
    pi = np.asarray(pi, dtype=float).reshape(-1)
    if not np.isfinite(pi).all() or np.any(pi < 0) or not np.any(pi > 0):
        raise ValueError(
            "Mixture weights must be finite, nonnegative and not all zero"
        )
    out = np.full(pi.shape, -np.inf)
    positive = pi > 0
    out[positive] = np.log(pi[positive])
    return out


def _sas_posterior(log_weights, hard=False):
    if np.isnan(log_weights).any() or np.isposinf(log_weights).any():
        raise ValueError("Mixture log weights contain invalid values")
    maximum = np.max(log_weights)
    if not np.isfinite(maximum):
        raise ValueError("No finite mixture log weight for this observation")
    if hard:
        result = np.zeros_like(log_weights)
        result[np.argmax(log_weights)] = 1
        return result
    weights = np.exp(log_weights - maximum)
    return weights / weights.sum()


def _sas_prepare_data(X, timeindex=None, curve=None, grid=None):
    """Canonicalize curves into contiguous blocks and one-based time indices.

    Long input retains first-appearance curve order. The original labels are
    recorded so the returned memberships can be mapped back to their subjects.
    """
    X = np.asarray(X, dtype=float)
    if not X.size or not np.isfinite(X).all():
        raise ValueError("X must contain finite observations")
    if X.ndim == 2:
        n_t, n_obs = X.shape
        if grid is None:
            grid = np.linspace(0, 1, n_t)
        grid = np.asarray(grid, dtype=float)
        if grid.ndim != 1 or len(grid) != n_t:
            raise ValueError("Length grid is wrong!")
        if (
            len(grid) < 2
            or not np.isfinite(grid).all()
            or np.any(np.diff(grid) <= 0)
        ):
            raise ValueError("grid must contain increasing finite locations")
        return {
            "x": X.ravel(order="F"),
            "timeindex": np.tile(np.arange(1, n_t + 1), n_obs),
            "curve": np.repeat(np.arange(1, n_obs + 1), n_t),
            "curve_labels": np.arange(1, n_obs + 1),
        }, grid
    if X.ndim != 1 or grid is None or timeindex is None or curve is None:
        raise ValueError("Long data require X, grid, timeindex and curve")
    grid = np.asarray(grid, dtype=float)
    if (
        grid.ndim != 1
        or len(grid) < 2
        or not np.isfinite(grid).all()
        or np.any(np.diff(grid) <= 0)
    ):
        raise ValueError("grid must contain increasing finite locations")
    indices = np.asarray(timeindex)
    labels = np.asarray(curve)
    if (
        indices.ndim != 1
        or labels.ndim != 1
        or not (len(X) == len(indices) == len(labels))
    ):
        raise ValueError("X, timeindex and curve must have equal lengths")
    if (
        grid.ndim != 1
        or not len(grid)
        or not np.all(np.isfinite(indices) & (indices == np.floor(indices)))
    ):
        raise ValueError("timeindex must contain integer grid positions")
    indices = indices.astype(int)
    if np.any(indices < 1) or np.any(indices > len(grid)):
        raise ValueError("timeindex must use one-based positions in grid")
    unique_labels = list(dict.fromkeys(labels.tolist()))
    groups = [np.flatnonzero(labels == label) for label in unique_labels]
    if any(not len(group) for group in groups):
        raise ValueError("curve labels must not contain missing values")
    order = np.concatenate(groups)
    return {
        "x": X[order],
        "timeindex": indices[order],
        "curve": np.concatenate(
            [np.full(len(group), i + 1) for i, group in enumerate(groups)]
        ),
        "curve_labels": np.asarray(unique_labels),
    }, grid


# Estimate noise variance sigma
def get_sigma(x, curve, time, S, piigivej, gcov, n_i, gamma, mu):
    N = piigivej.shape[0]
    K = piigivej.shape[1]
    q = gcov.shape[0]
    n_i = np.asarray(n_i, dtype=int)
    n_vec = np.empty(len(n_i) + 1, dtype=int)
    n_vec[0] = -1
    n_vec[1:] = np.cumsum(n_i) - 1
    mu = mu.T
    x = np.asarray(x).reshape(-1)
    designs = {}
    sigma_val = 0.0
    for i in range(N):
        start_idx = n_vec[i] + 1
        end_idx = n_vec[i + 1]
        y = x[start_idx : end_idx + 1]
        Si = S[start_idx : end_idx + 1, :]
        key = (Si.shape, Si.tobytes())
        if key not in designs:
            designs[key] = Si.T @ Si
        gcov_slice = gcov[:, i * q : (i + 1) * q]
        trace_term = np.sum(designs[key] * gcov_slice.T)
        residual = y[:, None] - Si @ (mu + gamma[i].T)
        sigma_val += piigivej[i] @ (
            np.sum(residual * residual, axis=0) + trace_term
        )
    return np.array(sigma_val)


# Compute numerator and denominator for mu update
def get_numden(x, curve, time, S, piigivej, gcov, n_i, gamma):
    N = piigivej.shape[0]
    K = piigivej.shape[1]
    q = gcov.shape[0]
    sum_num = np.zeros((K, q))
    den_blocks = np.zeros((K, q, q))
    rep1 = np.ones(len(n_i), dtype=int)
    n_vec = np.empty(len(n_i) + 1, dtype=int)
    n_vec[0] = -1
    n_vec[1:] = np.cumsum(n_i) - rep1
    x = np.asarray(x).reshape(-1)
    designs = {}
    for i in range(N):
        start_idx = n_vec[i] + 1
        end_idx = n_vec[i + 1] + 1
        y = x[start_idx:end_idx]
        Si = S[start_idx:end_idx, :]
        key = (Si.shape, Si.tobytes())
        if key not in designs:
            designs[key] = Si.T @ Si
        gram = designs[key]
        sum_num += piigivej[i, :, None] * (Si.T @ y - gamma[i] @ gram)
        den_blocks += piigivej[i, :, None, None] * gram
    sum_den = np.zeros((K * q, K * q))
    for group in range(K):
        index = slice(group * q, (group + 1) * q)
        sum_den[index, index] = den_blocks[group]
    return sum_num.ravel(), sum_den


# E-step: update posterior probabilities and random effects
def get_Estep(par, data, vars_, S, hard, n_i):
    gamma = vars_["gamma"]
    N = gamma.shape[0]
    K = gamma.shape[1]
    q = gamma.shape[2]
    x = data["x"]
    pi_mat = par["pi"]
    if pi_mat.ndim > 1:
        pi_vec = pi_mat.flatten()
    else:
        pi_vec = pi_mat
    log_pi = _sas_log_prior(pi_vec)
    piigivej = vars_["piigivej"].copy()
    rep1 = np.ones(len(n_i), dtype=int)
    n_vec = np.empty(len(n_i) + 1, dtype=int)
    n_vec[0] = -1
    n_vec[1:] = np.cumsum(n_i) - rep1
    Gamma = par["Gamma"]
    Cgamma = np.zeros_like(Gamma)
    mu1 = par["mu"]
    mu = mu1.T
    sigma = par["sigma"]
    gprod = np.zeros((q, q * N))
    gcov = np.zeros((q, q * N))
    covariance_cache = {}
    for i in range(N):
        ni_val = int(n_i[i])
        rep2 = np.eye(ni_val)
        start_index = n_vec[i] + 1
        end_index = n_vec[i + 1] + 1
        Si = S[start_index:end_index, :]
        y = x.reshape(-1, 1)[start_index:end_index, :]
        yrep = np.tile(y, (1, K))
        key = (Si.shape, Si.tobytes())
        if key not in covariance_cache:
            covx = Si @ Gamma @ Si.T + float(np.asarray(sigma).item()) * rep2
            covx_inv = cho_solve(
                cho_factor(covx, lower=True, check_finite=False),
                rep2,
                check_finite=False,
            )
            gain = Gamma @ Si.T @ covx_inv
            Cgamma = Gamma - gain @ Si @ Gamma
            covariance_cache[key] = covx_inv, gain, Cgamma
        covx_inv, gain, Cgamma = covariance_cache[key]
        centx = yrep - (Si @ mu)
        gamma[i, :, :] = (gain @ centx).T
        distances = np.sum(centx * (covx_inv @ centx), axis=0)
        piigivej[i, :] = _sas_posterior(log_pi - distances / 2, hard)
        gamma_row = gamma[i, :, :]
        pirep = np.tile(piigivej[i, :], (q, 1))
        temp_elem = np.multiply(gamma_row, pirep.T)
        gprodi = (gamma_row.T) @ temp_elem + Cgamma
        gprod[:, i * q : (i + 1) * q] = gprodi
        gcov[:, i * q : (i + 1) * q] = Cgamma
    return gamma, piigivej, gprod, gcov


# Compute log-likelihood with optional penalties
def loglik(
    parameters,
    data=None,
    X=None,
    timeindex=None,
    curve=None,
    grid=None,
    vars_=None,
    FullS=None,
    W=None,
    AW_vec=None,
    P_tot=None,
    lambda_s=None,
    lambda_l=None,
):
    if data is None:
        if X is None:
            raise ValueError("No data provided")
        data, grid = _sas_prepare_data(X, timeindex, curve, grid)
    CK = 0
    perc_rankpapp2 = None
    gamma_var = vars_["gamma"]
    pi_vals = parameters["pi"]
    log_pi = _sas_log_prior(pi_vals)
    S = FullS[np.array(data["timeindex"]) - 1, :]
    unique_curves = np.unique(data["curve"])
    N = len(unique_curves)
    G = gamma_var.shape[1]
    q = gamma_var.shape[2]
    Gamma_mat = parameters["Gamma"]
    if perc_rankpapp2 is not None:
        print(np.linalg.det(Gamma_mat))
        print(2)
        u, s, vh = np.linalg.svd(Gamma_mat)
        cumsum_ratio = np.cumsum(s) / np.sum(s)
        p = int(np.argmax(cumsum_ratio >= perc_rankpapp2))
        s[p + 1 :] = 0
        Gamma_mat = u @ np.diag(s) @ u.T
    if parameters.get("mu") is None:
        lambda_zero = parameters["lambda_zero"]
        part1 = np.full((q, G), lambda_zero)
        part2 = parameters["Lambda"] @ np.array(parameters["alpha"]).T
        mu = (part1 + part2).T
    else:
        mu = parameters["mu"]
    loglk = 0.0
    covariance_cache = {}
    sigma_val = float(np.asarray(parameters["sigma"]).item())
    for i in range(N):
        current_curve = unique_curves[i]
        idx = data["curve"] == current_curve
        y = np.ravel(data["x"][idx])
        Si = S[idx, :]
        ni = Si.shape[0]
        key = (Si.shape, Si.tobytes())
        if key not in covariance_cache:
            covx = Si @ Gamma_mat @ Si.T + sigma_val * np.eye(ni)
            factor = cho_factor(covx, lower=True, check_finite=False)
            covx_inv = cho_solve(factor, np.eye(ni), check_finite=False)
            log_normalizer = (
                -0.5 * ni * np.log(2 * np.pi) - np.log(np.diag(factor[0])).sum()
            )
            covariance_cache[key] = covx_inv, Si @ mu.T, log_normalizer
        covx_inv, means, log_normalizer = covariance_cache[key]
        residual = y[:, None] - means
        exponent = -0.5 * np.sum(residual * (covx_inv @ residual), axis=0)
        contribution = logsumexp(log_pi + log_normalizer + exponent)
        if not np.isfinite(contribution):
            raise ValueError("No finite log likelihood for this observation")
        loglk += contribution
    if (lambda_l is not None) or (lambda_s is not None):
        mu_vec = np.ravel(mu.T, order="F")
        p_l = 0.0
        if lambda_l is not None:
            p_l = lambda_l * (AW_vec.T @ np.abs(P_tot @ mu_vec))
        p_s = 0.0
        if lambda_s is not None:
            for ll in range(G):
                current_mu = mu[ll, :]
                p_s += current_mu.T @ W @ current_mu
            p_s = lambda_s * p_s
        pi_logs = np.log(pi_vals)
        if np.isnan(np.sum(pi_logs)):
            p_pi = CK * np.sum(pi_logs)
        else:
            p_pi = 0
        ploglk = loglk - p_l - p_s + p_pi
        out = np.round(np.array([loglk.item(), ploglk.item()]), 2)
    else:
        out = loglk
    return out


# Algorithm init
def sasfclust_init(
    data,
    pert=0,
    grid=list(np.linspace(0.01, 1, 100)),
    q=5,
    G=1,
    der=0,
    gamma_ada=1,
    lambda_s_ini=None,
    init="kmeans",
    varcon="diagonal",
    init_labels=None,
):

    # Produce spline basis matrix
    S = FullS = None
    basis = create_bspline_basis(rangeval=[grid[0], grid[-1]], nbasis=q)
    FullS = eval_basis(grid, basis)
    W = BsplineFunc(basis).penalty_matrix()
    S = FullS[data["timeindex"] - 1, :]
    P, P_tot = _sas_pairwise_operators(G, q)

    # Weight approximation L1 penalty
    order = q - len(basis["params"])
    breaks = basis["params"]
    ext_break = np.concatenate(
        [np.repeat(grid[0], order), breaks, np.repeat(grid[-1], order)]
    )
    weights_vec = np.repeat(
        (ext_break[order:] - ext_break[:-order]) / order,
        ((G - 1) ** 2 + (G - 1)) / 2,
    )
    N = len(np.unique(data["curve"]))
    if not 1 <= G <= N:
        raise ValueError("G must be between 1 and the number of curves")

    # Compute initial estimate of basis coefficients.
    if pert is not None:
        points = np.zeros((N, q))
        for i in range(N):
            Si = S[data["curve"] == np.unique(data["curve"])[i]]
            xi = data["x"][data["curve"] == np.unique(data["curve"])[i]]
            points[i, :] = (
                np.linalg.inv(Si.T @ Si + pert * np.eye(q)) @ Si.T @ xi
            )
    else:
        d = np.array(
            [
                len(data["curve"][data["curve"] == np.unique(data["curve"])[i]])
                for i in range(N)
            ]
        )
        e = [
            data["timeindex"][data["curve"] == np.unique(data["curve"])[i]]
            for i in range(N)
        ]
        if len(np.unique(d)) == 1 and all(
            np.array_equal(e[0], times) for times in e[1:]
        ):
            basis_start = basis
            grid_i = list(
                np.array(grid)[
                    data["timeindex"][
                        data["curve"] == np.unique(data["curve"])[0]
                    ]
                    - 1
                ]
            )
            X = np.array(
                [
                    data["x"][data["curve"] == i]
                    for i in np.unique(data["curve"])
                ]
            ).T
            loglam = np.arange(-10, 6.25, 0.25)
            Gcvsave = np.zeros(len(loglam))
            for i in range(len(loglam)):
                fdPari = fdpar(
                    fdobj=basis_start,
                    Lfdobj=2,
                    lambda_=10 ** loglam[i],
                    penmat=W,
                )
                Sm_i = BsplineFunc(fdPari).smooth_basis(grid_i, X)
                Gcvsave[i] = np.sum(Sm_i["gcv"])
            lambda_s_sm = (
                10 ** loglam[np.argmin(Gcvsave)]
                if lambda_s_ini is None
                else lambda_s_ini
            )
            fdPari = fdpar(
                fdobj=basis_start, Lfdobj=2, lambda_=lambda_s_sm, penmat=W
            )
            points = np.asarray(
                BsplineFunc(fdPari).smooth_basis(grid_i, X)["fd"]["coefs"].T
            )
        else:
            basis_start = basis
            loglam = np.arange(-3, 1.25, 0.25)
            Gcvsave = np.zeros((N, len(loglam)))
            points = np.zeros((N, q))
            lambda_s_i_vec = np.zeros(N)
            for i in range(N):
                xi = data["x"][
                    data["curve"] == np.unique(data["curve"])[i]
                ].reshape(-1, 1)
                grid_i = list(
                    np.array(grid)[
                        data["timeindex"][
                            data["curve"] == np.unique(data["curve"])[i]
                        ]
                        - 1
                    ]
                )
                for l in range(len(loglam)):
                    fdPari = fdpar(
                        fdobj=basis_start,
                        Lfdobj=2,
                        lambda_=10 ** loglam[l],
                        penmat=W,
                    )
                    Sm_i = BsplineFunc(fdPari).smooth_basis(grid_i, xi)
                    Gcvsave[i, l] = np.sum(Sm_i["gcv"])
                lambda_s_i_vec[i] = (
                    10 ** loglam[np.argmin(Gcvsave[i, :])]
                    if lambda_s_ini is None
                    else lambda_s_ini
                )
                fdPari = fdpar(
                    fdobj=basis_start,
                    Lfdobj=2,
                    lambda_=lambda_s_i_vec[i],
                    penmat=W,
                )
                points[i, :] = np.asarray(
                    BsplineFunc(fdPari).smooth_basis(grid_i, xi)["fd"]["coefs"]
                ).reshape(-1)

    # Initialize clusters
    if init_labels is not None:
        class_ = np.asarray(init_labels)
        if class_.shape != (N,) or not np.all(class_ == np.floor(class_)):
            raise ValueError("init_labels must contain one integer per curve")
        class_ = class_.astype(int)
        if np.array_equal(np.unique(class_), np.arange(1, G + 1)):
            class_ = class_ - 1
        if not np.array_equal(np.unique(class_), np.arange(G)):
            raise ValueError("init_labels must represent every cluster")
    elif G > 1:
        if init == "kmeans":
            class_ = batched_kmeans(points, G, n_init=10000).labels_
        elif init == "model-based":
            gmm = GaussianMixture(
                n_components=G,
                covariance_type="spherical",
                max_iter=1000,
                random_state=42,
            )
            class_ = gmm.fit_predict(points)
        elif init == "hierarchical":
            Z = linkage(points, method="ward")
            class_ = cut_tree(Z, n_clusters=[G]).ravel()
        else:
            raise ValueError("Wrong initialization!")
    else:
        class_ = np.zeros(N, dtype=int)
    if not np.array_equal(np.unique(class_), np.arange(G)):
        raise ValueError("Initialization must produce G nonempty clusters")
    piigivej = np.zeros((N, G))
    piigivej[np.arange(N), class_] = 1
    pi = np.mean(piigivej, axis=0)
    classmean = np.zeros((G, q))
    for k in range(G):
        classmean[k, :] = np.mean(points[class_ == k, :], axis=0)
    mu = mu_start = classmean
    gamma = np.zeros((N, G, q))
    gprod = None
    if G == 1:
        for i in range(N):
            gamma[i, :, :] = (points[i, :] - mu)[None, :]
            block = np.outer(gamma[i, 0, :], gamma[i, 0, :])
            gprod = block if gprod is None else np.hstack((gprod, block))
    else:
        for i in range(N):
            gamma[i, :, :] = (points[i, :] - mu)[None, :]
            block = gamma[i, :, :].T @ gamma[i, :, :]
            gprod = block if gprod is None else np.hstack((gprod, block))
    N = gamma.shape[0]
    ind = np.tile(np.eye(q, dtype=int), (N, 1))
    Gamma = gprod @ ind / N
    if varcon == "diagonal":
        Gamma = np.diag(np.diag(Gamma))
    elif varcon == "equal":
        Gamma = np.eye(q) * np.sum(np.diag(Gamma)) / q
    gcov = np.zeros((q, N * q))
    if G != 1:
        AW = np.zeros((((G - 1) ** 2 + (G - 1)) // 2, q))
        for i in range(q):
            product = np.dot(P, mu_start[:, i])
            AW[:, i] = 1 / (np.abs(product) ** gamma_ada)
        AW_vec = AW.flatten("F") * weights_vec
    else:
        AW_vec = np.ones(q)
    n = len(data["curve"])
    n_i = np.array(
        [
            len(data["curve"][data["curve"] == np.unique(data["curve"])[i]])
            for i in range(N)
        ]
    )
    sigma = (
        get_sigma(
            data["x"],
            data["curve"],
            data["timeindex"],
            S,
            piigivej,
            gcov,
            n_i,
            gamma,
            mu,
        )
        / n
    )
    if sigma.shape == (1, 1):
        sigma = np.array(sigma)[0]

    # Return results
    return {
        "S": S,
        "W": W,
        "AW_vec": AW_vec,
        "P_tot": P_tot,
        "P": P,
        "FullS": FullS,
        "parameters": {
            "mu": mu_start,
            "sigma": sigma,
            "pi": pi,
            "Gamma": Gamma,
        },
        "vars": {
            "gamma": gamma,
            "piigivej": piigivej,
            "gprod": gprod,
            "gcov": gcov,
        },
        "basis": basis,
    }


# M-step: update parameters given posterior probabilities
def sasfclust_Mstep(
    parameters,
    data,
    vars_,
    S,
    tol,
    hard,
    lambda_s,
    lambda_l,
    W,
    AW_vec,
    P_tot,
    par_LQA,
    CK,
    perc_rankpapp,
    varcon,
):
    G = parameters["mu"].shape[0]
    mu = parameters["mu"]
    gamma = vars_["gamma"]
    gcov = vars_["gcov"]
    curve = data["curve"]
    piigivej = vars_["piigivej"]
    N = gamma.shape[0]
    n = len(curve)
    q = S.shape[1]
    if hard:
        parameters["pi"] = np.repeat(1.0 / G, G)
    else:
        parameters["pi"] = (
            np.apply_along_axis(np.mean, 0, piigivej) * N + CK
        ) / (N + G * CK)
    ind = np.tile(np.eye(q, dtype=int), (N, 1))
    if perc_rankpapp is not None:
        gsvd = np.linalg.svd(vars_["gprod"] @ ind / N)
        p = np.where(np.cumsum(gsvd[1]) / np.sum(gsvd[1]) >= perc_rankpapp)[0][
            0
        ]
        gsvd[1][p:] = 0
        parameters["Gamma"] = gsvd[0] @ np.diag(gsvd[1]) @ gsvd[0].T
    else:
        parameters["Gamma"] = vars_["gprod"] @ ind / N

    if varcon == "diagonal":
        parameters["Gamma"] = np.diag(np.diag(parameters["Gamma"]))
    elif varcon == "equal":
        parameters["Gamma"] = (
            np.eye(q) * np.sum(np.diag(parameters["Gamma"])) / q
        )
    W_star = np.zeros((q * G, q * G))
    for i in range(G):
        W_star[i * q : (i + 1) * q, i * q : (i + 1) * q] = W
    n_i = np.array(
        [np.sum(curve == unique_curve) for unique_curve in np.unique(curve)]
    )
    numden = get_numden(
        data["x"],
        data["curve"],
        data["timeindex"],
        S,
        piigivej,
        gcov,
        n_i,
        gamma,
    )
    VY = numden[0]
    S_den = numden[1]
    z_int = 1
    diff_inter = 100
    mu_old = mu.copy()
    mu_system_base = S_den * (1 / parameters["sigma"]) + lambda_s * 2 * W_star
    # LQA optimization for mu with fusion penalty
    while diff_inter > par_LQA["eps_LQA"] and z_int <= par_LQA["MAX_iter_LQA"]:
        mu_vec = np.ravel(mu.T, order="F")
        diff_mat = np.abs(P_tot @ mu_vec)
        diff_mat[diff_mat < par_LQA["eps_diff"]] = par_LQA["eps_diff"]
        V_l = np.diag(AW_vec / (2 * diff_mat))
        mu_vec = _sas_solve(
            mu_system_base + 2 * lambda_l * P_tot.T @ V_l @ P_tot,
            VY / parameters["sigma"],
        )
        mu = mu_vec.reshape(G, q)
        diff_inter = np.sum(np.abs(mu - mu_old)) / np.sum(np.abs(mu_old))
        mu_old = mu.copy()
        z_int += 1
    sigma = get_sigma(
        data["x"],
        data["curve"],
        data["timeindex"],
        S,
        piigivej,
        gcov,
        n_i,
        gamma,
        mu,
    )
    sigma = np.array(sigma) / n
    parameters["mu"] = mu
    parameters["sigma"] = sigma
    return parameters


# Wrapper for E-step computation
def sasfclust_Estep(parameters, data, vars_, S, hard):
    unique_curves = np.unique(data["curve"])
    n_i = [np.sum(data["curve"] == uc) for uc in unique_curves]
    aa = get_Estep(parameters, data, vars_, S, hard, n_i)
    vars_["gamma"] = aa[0]
    vars_["piigivej"] = aa[1]
    vars_["gprod"] = aa[2]
    vars_["gcov"] = aa[3]
    return vars_


# Assign curves to clusters based on posterior probabilities
def classify(mod, data_new=None):
    parameters = mod["parameters"]
    vars_ = mod["vars"]
    if data_new is None:
        po_pr = vars_["piigivej"]
        return {"classes": np.argmax(po_pr, axis=1), "po_pr": po_pr}
    data = data_new
    gamma = vars_["gamma"]
    curve = data["curve"]
    pi_vec = parameters["pi"]
    if pi_vec.ndim > 1:
        pi_vec = pi_vec.flatten()
    log_pi = _sas_log_prior(pi_vec)
    S = mod["FullS"][data["timeindex"] - 1, :]
    unique_curves = np.unique(curve)
    N = len(unique_curves)
    G = gamma.shape[1]
    Gamma = parameters["Gamma"]
    po_pr = np.zeros((N, G))
    for i in range(N):
        current_curve = unique_curves[i]
        indices = np.where(curve == current_curve)[0]
        y = data["x"].reshape(-1, 1)[indices, :]
        time_indices = data["timeindex"][indices]
        Si = mod["FullS"][time_indices - 1, :]
        ni = Si.shape[0]
        invvar = np.eye(ni) / parameters["sigma"]
        covx = Si @ Gamma @ Si.T + np.linalg.inv(invvar)
        covx_inv = np.linalg.inv(covx)
        log_weights = log_pi.copy()
        for ll in range(G):
            mu_ll = parameters["mu"].T[:, ll]
            y_vec = y.flatten()
            diff = y_vec - (Si @ mu_ll)
            exponent = -0.5 * (diff @ (covx_inv @ diff.T))
            log_weights[ll] += exponent
        po_pr[i, :] = _sas_posterior(log_weights)
    if data_new is None:
        po_pr = vars_["piigivej"]
    classes = np.argmax(po_pr, axis=1)
    return {"classes": classes, "po_pr": po_pr}


# Multi-stage decision rule for parameter selection
def get_msdrule(par, sds, comb_list, m1, m2, m3):
    comb_list = np.asarray(comb_list)
    par = np.asarray(par)
    sds = np.asarray(sds)
    lambda_s_g = list(dict.fromkeys(comb_list[:, 1].tolist()))
    lambda_l_g = list(dict.fromkeys(comb_list[:, 2].tolist()))

    # First stage
    kk = 0
    max_vec_nc = []
    sd_vec_nc = []
    new_comb_list = np.zeros((len(lambda_s_g) * len(lambda_l_g), 3))
    for lamb_l in lambda_l_g:
        for lamb_s in lambda_s_g:
            indexes = np.where(
                (comb_list[:, 1] == lamb_s) & (comb_list[:, 2] == lamb_l)
            )[0]
            par_index = par[indexes]
            sd_index = sds[indexes]
            max_idx = np.argmax(par_index)
            subset = par_index[: max_idx + 1]
            threshold = par_index[max_idx] - m1 * sd_index[max_idx]
            cand = np.where(subset >= threshold)[0]
            onese = cand[0] if cand.size > 0 else max_idx
            max_vec_nc.append(par_index[onese])
            sd_vec_nc.append(sd_index[onese])
            new_comb_list[kk, :] = comb_list[indexes[onese], :]
            kk += 1
    max_vec_nc = np.array(max_vec_nc)
    sd_vec_nc = np.array(sd_vec_nc)

    # Second stage
    kk = 0
    max_vec_s = []
    sd_vec_s = []
    new_comb_list2 = np.zeros((len(lambda_l_g), 3))
    for lamb_l in lambda_l_g:
        indexes = np.where(new_comb_list[:, 2] == lamb_l)[0]
        par_index = max_vec_nc[indexes]
        sd_index = sd_vec_nc[indexes]
        max_idx = np.argmax(par_index)
        threshold = par_index[max_idx] - m2 * sd_index[max_idx]
        candidate_idxs = np.where(par_index >= threshold)[0]
        onese = candidate_idxs[-1] if candidate_idxs.size > 0 else max_idx
        max_vec_s.append(par_index[onese])
        sd_vec_s.append(sd_index[onese])
        new_comb_list2[kk, :] = new_comb_list[indexes[onese], :]
        kk += 1
    max_vec_s = np.array(max_vec_s)
    sd_vec_s = np.array(sd_vec_s)
    par_index_final = max_vec_s
    sd_index_final = sd_vec_s
    max_idx_final = np.argmax(par_index_final)
    range_val = abs(np.max(par_index_final) - np.min(par_index_final))
    if m3 * sd_index_final[max_idx_final] > 0.5 * range_val:
        lim = 0.5 * range_val
    else:
        lim = m3 * sd_index_final[max_idx_final]
    candidate_idxs_final = np.where(
        par_index_final >= par_index_final[max_idx_final] - lim
    )[0]
    onese_final = (
        candidate_idxs_final[-1]
        if candidate_idxs_final.size > 0
        else max_idx_final
    )
    new_comb_list3 = new_comb_list2[onese_final, :].astype(float)
    num_clusters_opt = new_comb_list3[0]
    lambda_s_opt = new_comb_list3[1]
    lambda_l_opt = new_comb_list3[2]
    return (num_clusters_opt, lambda_s_opt, lambda_l_opt)


# Compute fraction of zero differences (sparsity measure)
def get_zero(mod, mu_fd=None):
    mu = mod["parameters"]["mu"]
    K = mu.shape[0]
    if K != 1:
        FullS = mod["FullS"]
        P, _ = _sas_pairwise_operators(K, mu.shape[1])
        M = FullS @ (P @ mu).T
        fraction = np.sum(np.abs(M) < 1e-4) / M.size
        return fraction
    else:
        return np.nan
