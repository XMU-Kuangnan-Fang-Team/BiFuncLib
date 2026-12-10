"""Batched k-means++/Lloyd initialization for small dense curve datasets."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.utils import Bunch, check_random_state


def _distances(centers, X, x_norms):
    flat = centers.reshape(-1, centers.shape[-1])
    distances = (-2.0 * (flat @ X.T)).reshape(centers.shape[:-1] + (len(X),))
    distances += np.einsum("...d,...d->...", centers, centers)[..., None]
    distances += x_norms
    return np.maximum(distances, 0, out=distances)


def batched_kmeans(
    X,
    n_clusters,
    n_init=10000,
    max_iter=300,
    tol=1e-4,
    random_state=None,
    batch_size=1000,
):
    """Retain all restarts while batching their NumPy operations.

    The equally weighted double-precision path has the same k-means++
    sampling policy, Lloyd updates, and variance-scaled convergence tolerance
    as scikit-learn. It consumes random draws in restart order. Floating-point
    reductions may differ at rounding precision. Unsupported or degenerate
    inputs use the public scikit-learn solver.
    """
    X = np.asarray(X, dtype=np.float64, order="C")
    if X.ndim != 2 or X.shape[1] == 0 or not np.isfinite(X).all():
        raise ValueError("X must be a finite two-dimensional array")
    if n_clusters < 1 or n_clusters > len(X) or n_init < 1:
        raise ValueError("Invalid number of clusters or initializations")
    if max_iter < 1 or tol < 0 or batch_size < 1:
        raise ValueError("Invalid iteration, tolerance, or batch-size value")
    if (
        len(X) > 512
        or X.shape[1] > 512
        or n_clusters > 16
        or np.unique(X, axis=0).shape[0] < n_clusters
    ):
        return KMeans(
            n_clusters=n_clusters,
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
            algorithm="lloyd",
        ).fit(X)
    batch_size = min(
        batch_size, max(1, 2_000_000 // (len(X) * max(X.shape[1], n_clusters)))
    )
    mean = X.mean(axis=0)
    X = X - mean
    x_norms = np.einsum("ij,ij->i", X, X)
    threshold = np.mean(np.var(X, axis=0)) * tol
    rng = check_random_state(random_state)
    n_trials = 2 + int(np.log(n_clusters))
    # Each dense, equally weighted k-means++ restart draws one choice and
    # (k-1)*n_trials uniforms. Drawing them in a matrix preserves that order.
    draws = rng.uniform(size=(n_init, 1 + (n_clusters - 1) * n_trials))
    cdf = np.cumsum(np.full(len(X), 1.0 / len(X)))
    cdf /= cdf[-1]
    best = None
    fallback_count = 0
    for start in range(0, n_init, batch_size):
        block_draws = draws[start : start + batch_size]
        size = len(block_draws)
        row = np.arange(size)
        centers = np.empty((size, n_clusters, X.shape[1]))
        centers[:, 0] = X[
            np.minimum(
                np.searchsorted(cdf, block_draws[:, 0], side="right"),
                len(X) - 1,
            )
        ]
        closest = _distances(centers[:, 0], X, x_norms)
        potential = closest.sum(axis=1)
        for cluster in range(1, n_clusters):
            random_values = (
                block_draws[
                    :, 1 + (cluster - 1) * n_trials : 1 + cluster * n_trials
                ]
                * potential[:, None]
            )
            cumulative = np.cumsum(closest, axis=1)
            candidate_ids = (
                cumulative[:, None, :] < random_values[:, :, None]
            ).sum(axis=2)
            candidate_ids = np.minimum(candidate_ids, len(X) - 1)
            candidate_distances = _distances(X[candidate_ids], X, x_norms)
            np.minimum(
                closest[:, None, :],
                candidate_distances,
                out=candidate_distances,
            )
            candidate_potential = candidate_distances.sum(axis=2)
            chosen = candidate_potential.argmin(axis=1)
            centers[:, cluster] = X[candidate_ids[row, chosen]]
            closest = candidate_distances[row, chosen]
            potential = candidate_potential[row, chosen]
        initial_centers = centers.copy()
        labels = np.full((size, len(X)), -1, dtype=np.int32)
        active = np.arange(size)
        fallback = np.zeros(size, dtype=bool)
        iterations = np.zeros(size, dtype=int)
        for iteration in range(max_iter):
            if len(active) == 0:
                break
            previous = centers[active]
            distance = _distances(previous, X, x_norms)
            new_labels = distance.argmin(axis=1).astype(np.int32)
            unchanged = (new_labels == labels[active]).all(axis=1)
            updated = np.empty_like(previous)
            empty = np.zeros(len(active), dtype=bool)
            for cluster in range(n_clusters):
                membership = new_labels == cluster
                counts = membership.sum(axis=1)
                empty |= counts == 0
                updated[:, cluster] = (
                    membership.astype(float) @ X
                ) / np.maximum(counts, 1)[:, None]
            delta = updated - previous
            shift = np.einsum("bkd,bkd->b", delta, delta)
            labels[active] = new_labels
            centers[active] = updated
            iterations[active] = iteration + 1
            fallback[active[empty]] = True
            active = active[~(unchanged | (shift <= threshold) | empty)]
        # Degenerate empty-cluster cases use the public reference solver.
        # Supplied centers consume no extra random draws.
        for index in np.flatnonzero(fallback):
            reference = KMeans(
                n_clusters=n_clusters,
                n_init=1,
                init=initial_centers[index],
                max_iter=max_iter,
                tol=tol,
                algorithm="lloyd",
            ).fit(X)
            centers[index] = reference.cluster_centers_
            labels[index] = reference.labels_
            iterations[index] = reference.n_iter_
            fallback_count += 1
        ordinary = ~fallback
        if ordinary.any():
            labels[ordinary] = (
                _distances(centers[ordinary], X, x_norms)
                .argmin(axis=1)
                .astype(np.int32)
            )
        residual = X[None, :, :] - centers[row[:, None], labels]
        inertias = np.einsum("bnd,bnd->b", residual, residual)
        index = int(inertias.argmin())
        if best is None or inertias[index] < best.inertia_:
            best = Bunch(
                labels_=labels[index].copy(),
                cluster_centers_=centers[index].copy() + mean,
                inertia_=float(inertias[index]),
                n_iter_=int(iterations[index]),
            )
    best.fallback_count = fallback_count
    return best
