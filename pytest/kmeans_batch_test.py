"""Check the batched initializer against the public scikit-learn solver."""

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from BiFuncLib._kmeans import batched_kmeans
import BiFuncLib._kmeans as batch_module


@pytest.mark.parametrize(
    "shape,clusters,seed,max_iter",
    [
        ((46, 25), 2, 1, 300),
        ((47, 25), 3, 2, 300),
        ((93, 25), 2, 17, 300),
        ((30, 4), 5, 4, 300),
        ((19, 2), 1, 9, 300),
        ((31, 6), 3, 3, 1),
    ],
)
def test_matches_lloyd_with_all_restarts(shape, clusters, seed, max_iter):
    X = np.random.RandomState(718).normal(size=shape)
    reference_rng = np.random.RandomState(seed)
    batch_rng = np.random.RandomState(seed)
    reference = KMeans(
        n_clusters=clusters,
        n_init=32,
        max_iter=max_iter,
        random_state=reference_rng,
    ).fit(X)
    result = batched_kmeans(
        X,
        clusters,
        n_init=32,
        max_iter=max_iter,
        random_state=batch_rng,
        batch_size=7,
    )
    assert adjusted_rand_score(reference.labels_, result.labels_) == 1
    np.testing.assert_allclose(
        result.inertia_, reference.inertia_, rtol=1e-12, atol=1e-12
    )
    for expected, actual in zip(
        reference_rng.get_state(), batch_rng.get_state()
    ):
        np.testing.assert_array_equal(actual, expected)


def test_batch_boundaries_preserve_the_solution_and_rng():
    X = np.random.RandomState(56).normal(size=(46, 25))
    one = batched_kmeans(X, 3, n_init=61, batch_size=1, random_state=12)
    many = batched_kmeans(X, 3, n_init=61, batch_size=1000, random_state=12)
    assert adjusted_rand_score(one.labels_, many.labels_) == 1
    np.testing.assert_allclose(one.inertia_, many.inertia_, rtol=1e-12)


def test_degenerate_points_use_the_reference_solver():
    X = np.array([[0.0, 0.0], [0.0, 0.0], [2.0, 2.0], [2.0, 2.0]])
    with pytest.warns(UserWarning, match="distinct clusters"):
        result = batched_kmeans(X, 3, n_init=3, random_state=4)
    with pytest.warns(UserWarning, match="distinct clusters"):
        reference = KMeans(n_clusters=3, n_init=3, random_state=4).fit(X)
    np.testing.assert_array_equal(result.labels_, reference.labels_)
    np.testing.assert_allclose(result.inertia_, reference.inertia_, atol=1e-15)


def test_internal_empty_cluster_fallback_keeps_reference_labels(monkeypatch):
    X = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0], [7.0, 0.0]])
    captured = []
    reference_class = KMeans

    class Reference(reference_class):
        def fit(self, values, **kwargs):
            result = super().fit(values, **kwargs)
            captured.append(result.labels_.copy())
            return result

    monkeypatch.setattr(batch_module, "KMeans", Reference)
    # Simulate a distance-rounding degeneracy in the vectorized path. The
    # public reference fallback must survive the final assignment stage.
    monkeypatch.setattr(
        batch_module,
        "_distances",
        lambda centers, values, norms: np.zeros(
            centers.shape[:-1] + (len(values),)
        ),
    )
    result = batched_kmeans(X, 2, n_init=1, random_state=1)
    assert len(captured) == result.fallback_count == 1
    np.testing.assert_array_equal(result.labels_, captured[0])
    assert np.unique(result.labels_).size == 2


@pytest.mark.parametrize(
    "X", [np.array([[np.nan]]), np.ones(4), np.empty((4, 0))]
)
def test_invalid_data_is_rejected(X):
    with pytest.raises(ValueError, match="finite two-dimensional"):
        batched_kmeans(X, 1)
