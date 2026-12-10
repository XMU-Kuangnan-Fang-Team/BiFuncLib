# Changelog

## 1.2.0

### Correctness

- Order functional PCA eigenvalues and eigenvectors consistently before
  choosing a discriminative subspace in FunLBM.
- Use the functional basis metric for PCA projections and likelihoods,
  include mixing priors in conditional assignments, and normalize stabilized
  mixture weights. Correct label indexing and single-member block shapes.
- Correct the coefficient and pair ordering of the adaptive fusion operator
  in FunSAS when more than two groups are fitted.
- Handle single-group and irregularly sampled FunSAS inputs consistently.
- Build the default FunSAS tuning grids using floating-point negative powers.
- Report the objective belonging to the selected FunSparse solution.
- Use the global pairwise residual norms in FunPF's primal tolerance and
  include the ADMM penalty factor in its dual residual.

### Performance

- Compute functional basis inner products analytically or by polynomial
  quadrature where applicable, cache invariant basis calculations, and avoid
  unused PCA scores inside FunLBM.
- Batch small dense k-means++/Lloyd initializations in NumPy while retaining
  every requested restart and the original sampling order. Degenerate inputs
  fall back to scikit-learn.
- Reuse invariant local-clustering matrix products and pair indices.
- Solve complete-graph FunPF systems with four small Cholesky factorizations
  when curve Gram matrices agree, with checked CG fallback for other designs.
  Vectorize fusion updates and graph adjoints.

### Reproducibility

- Add deterministic numerical checks against reference calculations and
  explicit initialization/data-split controls for solver comparisons.
- Include diagnostic information for failed FunLBM candidates.
- Report actual FunPF convergence, residuals, tolerances, and solver choice.

The correctness fixes can change numerical results and selected tuning
parameters relative to 1.1.x. Existing replication scripts remain supported.
Cross-language random streams and native clustering implementations can
produce different trajectories even with the same integer seed.
