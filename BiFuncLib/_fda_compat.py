"""Accurate zero-order basis inner products, independent of GENetLib quadrature.

Fourier functions over one full period are orthonormal. B-spline products
are integrated exactly, up to rounding, by Gauss-Legendre quadrature on
each knot interval. Other smooth basis types use higher-order quadrature.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss
from GENetLib.fda_func import eval_basis


def basis_gram(basis):
    """Return integral B(t).T B(t) without modifying the basis object."""
    lo, hi = np.asarray(basis["rangeval"], dtype=float)
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("Basis range must be finite and increasing")
    nbasis = basis["nbasis"]
    drop = basis.get("dropind")
    n = nbasis - (len(drop) if drop is not None else 0)
    kind = basis["btype"]
    params = np.asarray(basis.get("params", []), dtype=float).ravel()
    if kind == "fourier" and params.size and params[0] == hi - lo:
        return np.eye(n)
    if kind == "bspline":
        order = nbasis - len(params)
        degree = max(1, order)
        breaks = np.unique(np.r_[lo, params, hi])
        breaks = breaks[(breaks >= lo) & (breaks <= hi)]
    else:
        degree = max(32, 2 * nbasis + 1)
        breaks = np.array([lo, hi])
    nodes, weights = leggauss(degree)
    gram = np.zeros((n, n))
    for left, right in zip(breaks[:-1], breaks[1:]):
        half = (right - left) / 2
        points = (left + right) / 2 + half * nodes
        values = np.asarray(eval_basis(points, basis), dtype=float)
        gram += values.T @ ((half * weights)[:, None] * values)
    return (gram + gram.T) / 2


def fd_inner_product(first, second, gram=None):
    """Inner products for functions represented in the same basis."""
    if gram is None:
        gram = basis_gram(first["basis"])
    a = np.asarray(first["coefs"])
    b = np.asarray(second["coefs"])
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    if a.shape[0] != gram.shape[0] or b.shape[0] != gram.shape[1]:
        raise ValueError("Coefficient and basis dimensions do not match")
    return a.T @ gram @ b
