import numpy as np
from sklearn.cluster import KMeans
from scipy.linalg import cholesky, solve, eigh, block_diag
import copy
from GENetLib.fda_func import create_bspline_basis, create_fourier_basis
from GENetLib.fda_func import inprod

from GENetLib.BsplineFunc import BsplineFunc
from BiFuncLib.fem_bifunc import fem_bifunc
from BiFuncLib._fda_compat import basis_gram


# Compute Adjusted Rand Index for clustering comparison
def ari(x, y):
    x = np.array(x).flatten()
    y = np.array(y).flatten()
    xx = x[:, None] == x
    yy = y[:, None] == y
    upper = np.triu_indices(len(x), k=1)
    xx_upper = xx[upper]
    yy_upper = yy[upper]
    a = np.sum(xx_upper & yy_upper)
    b = np.sum(xx_upper & ~yy_upper)
    c = np.sum(~xx_upper & yy_upper)
    d = np.sum(~xx_upper & ~yy_upper)
    ni = b + a
    nj = c + a
    abcd = a + b + c + d
    q = (ni * nj) / abcd
    ari_value = (a - q) / ((ni + nj) / 2 - q)
    return ari_value


# Create dummy (one-hot) encoding from cluster labels
def dummy(Z, K):
    Z = np.asarray(Z).astype(int)
    return np.eye(K, dtype=int)[Z - 1]


# Check and fix empty clusters by reassigning points
def empty_class_check(W, Pw=None, display=False):
    nb = 0
    while np.min(np.sum(W, axis=0)) < 1 and nb < 10:
        ll = np.where(np.sum(W, axis=0) < 1)[0]
        for l in ll:
            if Pw is None or len(Pw) == 0:
                ind = np.random.choice(W.shape[0], 1)[0]
            else:
                ind = np.argmax(Pw[:, l])
            W[ind, :] = np.zeros(W.shape[1])
            W[ind, l] = 1
        if display:
            print(
                "Warning: Class is becoming empty! A regularization has been done."
            )
        nb += 1
    return W


def _pca_geometry(fdobj):
    objects = fdobj if isinstance(fdobj, list) else [fdobj]
    matrices = [basis_gram(obj["basis"]) for obj in objects]
    W = block_diag(*matrices) if len(matrices) > 1 else matrices[0]
    return W, cholesky(W)


def _mypca_fd_core(fdobj, center=True, geometry=None, full=True):
    objects = fdobj if isinstance(fdobj, list) else [fdobj]
    if not objects:
        raise ValueError("Functional PCA needs at least one data object")
    coefficients = []
    means = []
    for obj in objects:
        values = np.asarray(obj["coefs"])
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError(
                "Functional PCA coefficients must be a finite matrix"
            )
        mean = np.mean(values, axis=1)
        coefficients.append((values - mean[:, None] if center else values).T)
        means.append(mean)
    if any(item.shape[0] != coefficients[0].shape[0] for item in coefficients):
        raise ValueError(
            "Functional PCA data objects must have equal curve counts"
        )
    coef = np.hstack(coefficients) if len(coefficients) > 1 else coefficients[0]
    if coef.shape[0] < 2:
        raise ValueError(
            "Functional PCA needs at least two curves in each block"
        )
    W, W_chol = _pca_geometry(fdobj) if geometry is None else geometry
    # W = R.T @ R for an upper Cholesky factor R. Transform observations
    # with R.T; C @ R would give incorrect components for non-diagonal W.
    mat_interm = 1 / np.sqrt(coef.shape[0] - 1) * np.dot(coef, W_chol.T)
    cov = mat_interm.T @ mat_interm
    # This is a symmetric covariance: retain decreasing eigenvalues, as R's
    # Eigen does. General eig() neither exploits symmetry nor sorts its output.
    values, vectors = eigh(cov)
    values = np.maximum(values[::-1], 0)
    bj = solve(W_chol, vectors[:, ::-1])
    result = {"values": values, "U": bj, "Wmat": W}
    if full:
        mean_fd = copy.deepcopy(fdobj)
        if center:
            targets = mean_fd if isinstance(mean_fd, list) else [mean_fd]
            for target, mean in zip(targets, means):
                target["coefs"] = mean[:, None]
        if isinstance(fdobj, list):
            harmonics = []
            offset = 0
            for obj, coef_part in zip(objects, coefficients):
                part = copy.deepcopy(obj)
                count = coef_part.shape[1]
                part["coefs"] = bj[offset : offset + count, :]
                harmonics.append(part)
                offset += count
        else:
            harmonics = copy.deepcopy(objects[0])
            harmonics["coefs"] = bj
        total = np.sum(values)
        result.update(
            {
                "harmonics": harmonics,
                "scores": coef @ W @ bj,
                "varprop": (
                    values / total if total > 0 else np.zeros_like(values)
                ),
                "meanfd": mean_fd,
            }
        )
    return result


# Public PCA keeps every output; the internal M-step requests only what it uses.
def mypca_fd(fdobj_, center=True):
    """Functional PCA; list input returns one harmonic FD per input basis."""
    return _mypca_fd_core(fdobj_, center=center)


def _block_matrix(values, row_mask, col_mask):
    block = values[row_mask, :, :][:, col_mask, :]
    if not block.shape[0] or not block.shape[1]:
        raise ValueError("One bicluster is empty")
    return np.column_stack(
        [block[:, :, index].flatten("F") for index in range(block.shape[2])]
    )


# Cattell scree test to determine number of components
def cattell(x, thd=0.01):
    sc = np.abs(np.diff(x))
    p = len(x)
    d = p - 1
    for j in range(p - 2):
        if np.prod(sc[(j + 1) :] < thd * np.max(sc)):
            d = j + 1
            break
    return d


def _projection_context(Q, gram):
    return gram, Q, np.dot(gram, Q)


def _projection_norms(centered, projection):
    # Functional L2 geometry: Q.T @ W @ Q == I. Using Euclidean norms of
    # coefficient projections is valid only for an orthonormal input basis.
    gram, Q, weighted_Q = projection
    scores = centered @ weighted_Q
    residual = centered - scores @ Q.T
    signal_norm = np.sum(np.square(scores), axis=1)
    residual_norm = np.sum((residual @ gram) * residual, axis=1)
    return signal_norm, np.maximum(residual_norm, 0)


# Compute assignment cost with basis geometry already evaluated.
def _estep_cost(xx, mu, a, b, d, projection, k, l, prior):
    nbasis = xx.shape[1]
    signal_norm, residual_norm = _projection_norms(xx - mu[k, l, :], projection)
    A = (
        1 / a[k, l] * signal_norm
        + 1 / b[k, l] * residual_norm
        + d[k, l] * np.log(a[k, l])
        + (nbasis - d[k, l]) * np.log(b[k, l])
        - 2 * np.log(prior)
    )
    return A.T


# Compute cost for row cluster assignment
def estep_Z_cost(xx, alpha, beta, mu, a, b, d, Q, k, l, Wmat):
    projection = _projection_context(Q[k][l], Wmat[k][l])
    return _estep_cost(xx, mu, a, b, d, projection, k, l, beta[l])


# Compute cost for column cluster assignment
def estep_W_cost(xx, alpha, beta, mu, a, b, d, Q, k, l, Wmat):
    projection = _projection_context(Q[k][l], Wmat[k][l])
    return _estep_cost(xx, mu, a, b, d, projection, k, l, alpha[k])


# Compute log-likelihood cost for given block
def estep_lik_cost(xx, alpha, beta, mu, a, b, d, Q, k, l, Wmat):
    nbasis = xx.shape[1]
    projection = _projection_context(Q[k][l], Wmat[k][l])
    signal_norm, residual_norm = _projection_norms(xx - mu[k, l, :], projection)
    A = (
        1 / a[k, l] * signal_norm
        + 1 / b[k, l] * residual_norm
        + d[k, l] * np.log(a[k, l])
        + (nbasis - d[k, l]) * np.log(b[k, l])
        + nbasis * np.log(2 * np.pi)
    )
    return A.T


# E-step: update row cluster probabilities
def estep_Z(X, alpha, beta, mu, a, b, d, Q, W, Wmat):
    K = len(alpha)
    L = len(beta)
    P = np.full((X.shape[0], K), np.nan)
    # Assignment costs only read these slices; reuse each column partition.
    col_masks = [W[:, l] == 1 for l in range(L)]
    col_counts = [np.sum(W[:, l]) for l in range(L)]
    col_data = [X[:, mask, :] for mask in col_masks]
    for k in range(K):
        A = np.full((X.shape[0], X.shape[1]), np.nan)
        for l in range(L):
            Xl = col_data[l]
            if col_counts[l] == 1 or Xl.shape[1]:
                projection = _projection_context(Q[k][l], Wmat[k][l])
            if col_counts[l] == 1:
                A[:, col_masks[l]] = _estep_cost(
                    Xl[:, 0, :], mu, a, b, d, projection, k, l, beta[l]
                ).reshape(-1, 1)
            else:
                A[:, col_masks[l]] = np.column_stack(
                    [
                        _estep_cost(
                            Xl[:, j, :], mu, a, b, d, projection, k, l, beta[l]
                        ).T
                        for j in range(Xl.shape[1])
                    ]
                )
        P[:, k] = np.sum(-1 / 2 * A, axis=1) + np.log(alpha[k])
    return _row_probabilities(P)


# E-step: update column cluster probabilities
def estep_W(X, alpha, beta, mu, a, b, d, Q, Z, Wmat):
    K = len(alpha)
    L = len(beta)
    P = np.full((X.shape[1], L), np.nan)
    # Assignment costs only read these slices; reuse each row partition.
    row_masks = [Z[:, k] == 1 for k in range(K)]
    row_counts = [np.sum(Z[:, k]) for k in range(K)]
    row_data = [X[mask, :, :] for mask in row_masks]
    for l in range(L):
        A = np.full((X.shape[0], X.shape[1]), np.nan)
        for k in range(K):
            Xk = row_data[k]
            if row_counts[k] == 1 or Xk.shape[1]:
                projection = _projection_context(Q[k][l], Wmat[k][l])
            if row_counts[k] == 1:
                A[row_masks[k], :] = _estep_cost(
                    Xk[0, :, :], mu, a, b, d, projection, k, l, alpha[k]
                ).reshape(1, -1)
            else:
                A[row_masks[k], :] = np.column_stack(
                    [
                        _estep_cost(
                            Xk[:, j, :], mu, a, b, d, projection, k, l, alpha[k]
                        ).T
                        for j in range(Xk.shape[1])
                    ]
                )
        P[:, l] = np.sum(-1 / 2 * A, axis=0) + np.log(beta[l])
    return _row_probabilities(P)


def _row_probabilities(log_scores):
    maxima = np.max(log_scores, axis=1, keepdims=True)
    if not np.isfinite(maxima).all():
        raise ValueError("No finite assignment likelihood for one observation")
    weights = np.exp(log_scores - maxima)
    return weights / np.sum(weights, axis=1, keepdims=True)


# Compute complete data log-likelihood
def compute_complete_likelihood(X, alpha, beta, mu, a, b, d, Q, Z, W, Wmat):
    K, L = len(alpha), len(beta)
    lik = np.sum(Z @ np.log(alpha)) + np.sum(W @ np.log(beta))
    for l in range(L):
        for k in range(K):
            Xkl = _block_matrix(X, Z[:, k] == 1, W[:, l] == 1)
            lik = lik - 0.5 * np.sum(
                estep_lik_cost(Xkl, alpha, beta, mu, a, b, d, Q, k, l, Wmat)
            )
    return lik


# Compute mode (most frequent value) along axis
def mode(x):
    ux, first, counts = np.unique(x, return_index=True, return_counts=True)
    tied = np.flatnonzero(counts == np.max(counts))
    return ux[tied[np.argmin(first[tied])]]


def _sem_converged(likelihood, last_index, burn):
    completed = last_index + 1
    if burn <= 5 or completed <= burn or completed < 6:
        return False
    window = likelihood[last_index - 5 : last_index + 1]
    return np.sum(np.abs(np.diff(window))) < 1e-6


def _normalized_weights(weights):
    weights = np.asarray(weights, dtype=float)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Mixture weights must be finite and positive")
    return weights / np.sum(weights)


# Main funLBM algorithm for functional biclustering
def lbm_main_func(
    data,
    K,
    L,
    maxit=100,
    burn=50,
    basis_name="fourier",
    nbasis=15,
    gibbs_it=5,
    display=False,
    init="kmeans",
):
    X = copy.deepcopy(data)
    if not isinstance(X, list):
        N, p, T = X.shape
    else:
        N, p, T = X[0].shape

    # Create basis functions
    if basis_name == "spline":
        basis = create_bspline_basis((0, T), nbasis)
    elif basis_name == "fourier":
        basis = create_fourier_basis((0, T), nbasis)
    else:
        raise ValueError("Unavailable basis functions!")
    nbasis = basis["nbasis"]

    # Calculate functional coefficients
    if not isinstance(X, list):
        Xcol = np.column_stack(
            [X[:, :, t].flatten("F") for t in range(X.shape[2])]
        )
        obj = BsplineFunc(basis).smooth_basis(np.arange(1, T + 1), Xcol.T)["fd"]
        Coefs3 = obj["coefs"].T
        C_tot = np.full((N, p, nbasis), np.nan)
        for j in range(p):
            C_tot[:, j, :] = Coefs3[j * N : (j + 1) * N, :]
        X_tot = X.copy()
    else:
        obj = []
        fus = []
        Coefs2 = []
        for i in range(len(X)):
            X_sel = X[i]
            Xcol = np.column_stack(
                [X_sel[:, :, t].flatten("F") for t in range(X_sel.shape[2])]
            )
            obj_s = BsplineFunc(basis).smooth_basis(
                np.arange(1, T + 1), Xcol.T
            )["fd"]
            Coefs = obj_s["coefs"].T
            C = np.full((N, p, nbasis), np.nan)
            for j in range(p):
                C[:, j, :] = Coefs[j * N : (j + 1) * N, :]
            fus.append(C)
            obj.append(obj_s)
            Coefs2.append(Coefs)
        C_tot = np.concatenate(fus, axis=2)
        X_tot = np.concatenate(X, axis=2)
        Coefs3 = np.concatenate(Coefs2, axis=1)

    # Initialize parameter Z
    if init == "kmeans":
        if not isinstance(X, list):
            z1 = np.random.choice(
                np.arange(N), size=int(0.3 * N), replace=False
            )
            z2 = np.random.choice(
                np.arange(p), size=int(0.3 * p), replace=False
            )
            obj_s = BsplineFunc(basis).smooth_basis(
                np.arange(1, T + 1), Xcol.T
            )["fd"]
            Coefs3_ech = obj_s["coefs"].T
        else:
            z1 = np.random.choice(
                np.arange(N), size=int(0.3 * N), replace=False
            )
            z2 = np.random.choice(
                np.arange(p), size=int(0.3 * p), replace=False
            )
            Coefs2_ech = []
            for i in range(len(X)):
                X_sel = X[i][np.ix_(z1, z2, range(T))]
                Xcol = np.column_stack(
                    [X_sel[:, :, t].flatten("F") for t in range(X_sel.shape[2])]
                )
                obj_s = BsplineFunc(basis).smooth_basis(
                    np.arange(1, T + 1), Xcol.T
                )["fd"]
                Coefs = obj_s["coefs"].T
                Coefs2_ech.append(Coefs)
            Coefs3_ech = np.concatenate(Coefs2_ech, axis=1)
    alpha = np.ones(K) / K
    beta = np.ones(L) / L
    if display:
        print("Initialization: FunFEM...")
    if init == "funFEM":
        if basis_name == "spline":
            basisfunFEM = create_bspline_basis((0, p * T), nbasis)
        elif basis_name == "fourier":
            basisfunFEM = create_fourier_basis((0, p * T), nbasis)
        if not isinstance(X, list):
            fd = BsplineFunc(basisfunFEM).smooth_basis(
                np.arange(1, p * T + 1), np.vstack(np.transpose(X, (2, 1, 0)))
            )["fd"]
            while True:
                try:
                    out_funFEM = fem_bifunc(
                        fd, np.atleast_1d(K).tolist(), maxit=10
                    )
                    break
                except ValueError:
                    print("Rerun")
            Z = np.apply_along_axis(
                lambda x: (x >= np.max(x)).astype(int), 1, out_funFEM["P"]
            )
        else:
            fd = BsplineFunc(basisfunFEM).smooth_basis(
                np.arange(1, p * T + 1),
                np.vstack(np.transpose(X[0], (2, 1, 0))),
            )["fd"]
            while True:
                try:
                    out_funFEM = fem_bifunc(
                        fd, np.atleast_1d(K).tolist(), maxit=10
                    )
                    break
                except ValueError:
                    print("Rerun")
            Z = np.apply_along_axis(
                lambda x: (x >= np.max(x)).astype(int), 1, out_funFEM["P"]
            )
    elif init == "kmeans":
        if display:
            print("Initialization: kmeans...")
        data = np.array([X_tot[i, :, :].flatten("F") for i in range(N)])
        cls_ = KMeans(n_clusters=K, n_init=1, init="random").fit(data).labels_
        Z = dummy(cls_ + 1, K)
    else:
        print("Initialization: random...")
        Z = np.random.multinomial(1, alpha / np.sum(alpha), size=N)
    Z = empty_class_check(Z)
    if display:
        print("Z:", np.sum(Z, axis=0))

    # Initialize parameter W
    if init == "funFEM":
        if basis_name == "spline":
            basisfunFEM = create_bspline_basis((0, N * T), nbasis)
        elif basis_name == "fourier":
            basisfunFEM = create_fourier_basis((0, N * T), nbasis)
        if not isinstance(X, list):
            fd = BsplineFunc(basisfunFEM).smooth_basis(
                np.arange(1, N * T + 1), np.vstack(np.transpose(X, (2, 0, 1)))
            )["fd"]
            while True:
                try:
                    out_funFEM = fem_bifunc(
                        fd, np.atleast_1d(L).tolist(), maxit=10
                    )
                    break
                except ValueError:
                    continue
            W = np.apply_along_axis(
                lambda x: (x >= np.max(x)).astype(int), 1, out_funFEM["P"]
            )
        else:
            fd = BsplineFunc(basisfunFEM).smooth_basis(
                np.arange(1, N * T + 1),
                np.vstack(np.transpose(X[0], (2, 0, 1))),
            )["fd"]
            while True:
                try:
                    out_funFEM = fem_bifunc(
                        fd, np.atleast_1d(L).tolist(), maxit=10
                    )
                    break
                except ValueError:
                    print("Rerun")
            W = np.apply_along_axis(
                lambda x: (x >= np.max(x)).astype(int), 1, out_funFEM["P"]
            )
    elif init == "kmeans":
        data = np.array([X_tot[:, j, :].flatten("F") for j in range(p)])
        cls_ = KMeans(n_clusters=L, n_init=1, init="random").fit(data).labels_
        W = dummy(cls_ + 1, L)
    else:
        W = np.random.multinomial(1, beta / np.sum(beta), size=p)
    W = empty_class_check(W)
    if display:
        print("W:", np.sum(W, axis=0))

    # Initialize other parameters
    Q = [[[] for _ in range(L)] for _ in range(K)]
    Wmat = [[[] for _ in range(L)] for _ in range(K)]
    if not isinstance(X, list):
        mu = np.full((K, L, nbasis), np.nan)
    else:
        mu = np.full((K, L, len(X) * nbasis), np.nan)
    if init == "kmeans":
        base_coefs = np.mean(Coefs3_ech, axis=0)
    else:
        base_coefs = np.mean(Coefs3, axis=0)
    for l in range(L):
        mu[:, l, :] = (
            np.tile(base_coefs, K)
            + np.tile(
                np.random.normal(0, 0.01, K * nbasis), base_coefs.size // nbasis
            )
        ).reshape(K, -1)
    a = np.full((K, L), np.nan)
    b = np.full((K, L), np.nan)
    d = np.full((K, L), np.nan)
    lik = np.full(maxit, np.nan)
    Alphas = np.full((maxit, K), np.nan)
    Betas = np.full((maxit, L), np.nan)
    Zs = np.full((N, maxit), np.nan)
    Ws = np.full((p, maxit), np.nan)
    Alphas[0, :] = alpha
    Betas[0, :] = beta
    Zs[:, 0] = np.argmax(Z, axis=1)
    Ws[:, 0] = np.argmax(W, axis=1)
    # Basis geometry stays fixed while only block coefficients change.
    pca_geometry = _pca_geometry(obj)

    # SEM-Gibbs iteration
    for it in range(maxit):
        if display:
            print(f"Iteration {it+1}/{maxit}", end=" ")
        # M step
        for k in range(K):
            for l in range(L):
                x = _block_matrix(C_tot, Z[:, k] == 1, W[:, l] == 1)
                if x.ndim == 1:
                    x = x.reshape(1, -1)
                alpha[k] = np.sum(Z[:, k] == 1) / N
                alpha[alpha < 0.05] = 0.05
                beta[l] = np.sum(W[:, l] == 1) / p
                beta[beta < 0.05] = 0.05
                mu[k, l, :] = np.mean(x, axis=0)
                if not isinstance(X, list):
                    obj["coefs"] = x.T
                else:
                    for f in range(len(X)):
                        obj[f]["coefs"] = x[:, f * nbasis : (f + 1) * nbasis].T
                dc = _mypca_fd_core(obj, geometry=pca_geometry, full=False)
                d[k, l] = cattell(dc["values"])
                a[k, l] = np.mean(dc["values"][: int(d[k, l])])
                b[k, l] = np.mean(
                    dc["values"][int(d[k, l]) : len(dc["values"])]
                )
                # Degenerate blocks need positive variances for finite densities.
                a[k, l] = max(a[k, l], 1e-6)
                b[k, l] = max(b[k, l], 1e-6)
                Q[k][l] = dc["U"][:, : int(d[k, l])]
                Wmat[k][l] = dc["Wmat"]

        # The existing 0.05 floor above is stabilization, not extra mass.
        alpha = _normalized_weights(alpha)
        beta = _normalized_weights(beta)

        # SE step
        for r in range(gibbs_it):
            # Update Z
            Pz = estep_Z(C_tot, alpha, beta, mu, a, b, d, Q, W, Wmat)
            Z = np.array([np.random.multinomial(1, row) for row in Pz])
            Z = empty_class_check(Z, Pz)
            if display:
                print("Z:", np.sum(Z, axis=0))
            # Update W
            Pw = estep_W(C_tot, alpha, beta, mu, a, b, d, Q, Z, Wmat)
            W = np.array([np.random.multinomial(1, row) for row in Pw])
            W = empty_class_check(W, Pw)
            if display:
                print("W:", np.sum(W, axis=0))
            if np.min(np.sum(W, axis=0)) < 1 or np.min(np.sum(Z, axis=0)) < 1:
                raise Exception(
                    "One class is empty, re-run the algorithm or choose an other number of clusters"
                )
        lik[it] = compute_complete_likelihood(
            C_tot, alpha, beta, mu, a, b, d, Q, Z, W, Wmat
        )
        Alphas[it, :] = alpha
        Betas[it, :] = beta
        Zs[:, it] = np.argmax(Z, axis=1)
        Ws[:, it] = np.argmax(W, axis=1)
        if _sem_converged(lik, it, burn):
            burn = it + 1 - 5
            break

    # Averaging and computing MAP parameters
    posterior_start = max(0, burn - 1)
    alpha = _normalized_weights(
        np.mean(Alphas[posterior_start : it + 1, :], axis=0)
    )
    beta = _normalized_weights(
        np.mean(Betas[posterior_start : it + 1, :], axis=0)
    )
    Z = dummy(
        np.apply_along_axis(mode, 1, Zs[:, posterior_start : it + 1]) + 1, K
    )
    Z = empty_class_check(Z, Pz)
    W = dummy(
        np.apply_along_axis(mode, 1, Ws[:, posterior_start : it + 1]) + 1, L
    )
    W = empty_class_check(W, Pw)
    for k in range(K):
        for l in range(L):
            x = _block_matrix(C_tot, Z[:, k] == 1, W[:, l] == 1)
            mu[k, l, :] = np.mean(x, axis=0)
            if not isinstance(X, list):
                obj["coefs"] = x.T
            else:
                for f in range(len(X)):
                    obj[f]["coefs"] = x[:, f * nbasis : (f + 1) * nbasis].T
            dc = _mypca_fd_core(obj, geometry=pca_geometry, full=False)
            d[k, l] = cattell(dc["values"])
            a[k, l] = np.mean(dc["values"][: int(d[k, l])])
            b[k, l] = np.mean(dc["values"][int(d[k, l]) : len(dc["values"])])
            a[k, l] = max(a[k, l], 1e-6)
            b[k, l] = max(b[k, l], 1e-6)
            Q[k][l] = dc["U"][:, : int(d[k, l])]
            Wmat[k][l] = dc["Wmat"]
    b[b < 1e-6] = 1e-6

    # ICL-BIC criterion
    if not isinstance(X, list):
        nbasis2 = nbasis
    else:
        nbasis2 = len(X) * nbasis
    nu = K * L * (nbasis2 + 2) + np.sum(d * (nbasis2 - (d + 1) / 2))
    crit = (
        compute_complete_likelihood(
            C_tot, alpha, beta, mu, a, b, d, Q, Z, W, Wmat
        )
        - ((K - 1) / 2) * np.log(N)
        - ((L - 1) / 2) * np.log(p)
        - (nu / 2) * np.log(N * p)
    )

    # Return results
    prms = {
        "alpha": alpha,
        "beta": beta,
        "mu": mu,
        "a": a,
        "b": b,
        "d": d,
        "Q": Q,
    }
    allPrms = {
        "Alphas": Alphas[: it + 1, :],
        "Betas": Betas[: it + 1, :],
        "Zs": Zs[:, : it + 1],
        "Ws": Ws[:, : it + 1],
    }
    out = {
        "basisName": basis_name,
        "nbasis": nbasis,
        "T": T,
        "K": K,
        "L": L,
        "prms": prms,
        "Z": Z,
        "W": W,
        "row_clust": np.argmax(Z, axis=1),
        "col_clust": np.argmax(W, axis=1),
        "allPrms": allPrms,
        "loglik": lik,
        "icl": crit,
    }
    return out
