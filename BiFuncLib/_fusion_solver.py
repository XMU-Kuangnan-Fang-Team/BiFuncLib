"""Small exact solves for the complete row/column fusion graph."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


class CompleteGraphSolver:
    """Solve the fusion Kronecker sum when all curve Gram matrices agree.

    The row and column complete-graph Laplacians have eigenvalues 0/n and
    0/q. Grand means, row contrasts, column contrasts, and interactions
    therefore need only four coefficient-sized Cholesky factorizations.
    No inverse or full coefficient-system matrix is formed here.
    """

    def __init__(self, gram, penalty, n, q, gamma1, theta):
        self.n, self.q = int(n), int(q)
        self.base = np.asarray(gram, dtype=float) + gamma1 * np.asarray(penalty)
        self.p = self.base.shape[0]
        if (
            self.base.shape != (self.p, self.p)
            or self.n < 1
            or self.q < 1
            or theta <= 0
            or not np.isfinite(self.base).all()
        ):
            raise ValueError("Invalid complete-graph system")
        self.theta = theta
        identity = np.eye(self.p)
        self.factors = [
            cho_factor(self.base + shift * identity, check_finite=False)
            for shift in (
                0,
                theta * self.n,
                theta * self.q,
                theta * (self.n + self.q),
            )
        ]

    def _solve_component(self, values, factor):
        result = cho_solve(
            factor, values.reshape(-1, self.p).T, check_finite=False
        ).T
        return result.reshape(values.shape)

    def solve(self, rhs):
        rhs = np.asarray(rhs, dtype=float)
        if (
            rhs.shape != (self.n * self.q * self.p,)
            or not np.isfinite(rhs).all()
        ):
            raise ValueError(
                "Fusion right-hand side has invalid shape or values"
            )
        values = rhs.reshape(self.n, self.q, self.p)
        grand = values.mean(axis=(0, 1), keepdims=True)
        rows = values.mean(axis=1, keepdims=True) - grand
        columns = values.mean(axis=0, keepdims=True) - grand
        interactions = values - grand - rows - columns
        result = (
            self._solve_component(grand, self.factors[0])
            + self._solve_component(rows, self.factors[1])
            + self._solve_component(columns, self.factors[2])
            + self._solve_component(interactions, self.factors[3])
        )
        if not np.isfinite(result).all():
            raise np.linalg.LinAlgError(
                "Fusion solve produced non-finite coefficients"
            )
        return result.ravel()

    def matvec(self, coefficients):
        values = np.asarray(coefficients).reshape(self.n, self.q, self.p)
        result = values @ self.base.T
        result += self.theta * (
            self.n * values - values.sum(axis=0, keepdims=True)
        )
        result += self.theta * (
            self.q * values - values.sum(axis=1, keepdims=True)
        )
        return result.ravel()
