# Local, Sparse and PF correctness scope for 1.2.0

These checks use tiny independent numerical cases and original R kernel outputs;
they are not complete repeated replication runs.

## Local

- The default `rep_num=100` and the 25 K-means restarts per repetition are retained.
  Batched K-means replaces only the repeated public sklearn calls. A fixed
  coefficient case checks both returned centers and NumPy random state against
  public sklearn, using two repetitions rather than 100 whole-model fits.
- The gradient reuses `Z.T @ Z + lambda1 * D`, matching the R mathematical
  expression. Pair-distance graph construction uses the same upper-triangle pair
  order without materializing an unnecessary full distance matrix.
- A single deterministic gradient step is checked against original R. Native R
  and sklearn initialization are different algorithms; identical seeds do not
  imply identical cross-language random starting states. Earlier R timings used
  `nstart=1`, whereas Python retains `n_init=25`.

## Sparse

- The returned `best_obj` now belongs to the selected minimum-objective fit;
  previously the selected fit and the reported maximum objective were inconsistent.
- Production stopping is retained. The original R loop does not refresh its
  stopping variables and therefore consumes a fixed iteration budget; that defect
  is not copied into Python. The benchmark helper can compare a declared fixed
  number of weight updates with shared cluster labels, independently of production
  convergence and native K-means initialization.
- The existing rule for choosing across candidate K values is unchanged. The
  original fixed-K R function does not establish an alternative cross-K policy.

## PF

- Primal tolerances use the full pairwise Frobenius norm, as in the original R
  formula. The former maximum-single-pair norm is not equivalent. A targeted test
  distinguishes the two formulas.
- Dual residuals include the `theta` multiplier required by the ADMM stationarity
  equation; tolerances use the unscaled multipliers. At `theta=1`, used in the
  replication and controlled timing, this correction leaves values unchanged.
- Complete-graph pair updates and incidence adjoints are vectorized without
  reducing the number of ADMM steps, parameter candidates or BIC stages.
- Identical curve Gram matrices permit an exact four-subspace solution using four
  small Cholesky factors. Other designs use the existing CG target `rtol=1e-6` and
  `maxiter=1000`; a nonzero solver status now raises instead of silently returning
  an unconverged linear solution.
- The public sparse `matrix` and `UTY` keys remain available. The cached exact
  solver is used only after checking dimensions and a SHA-256 snapshot of the
  current CSR shape/data/indices/indptr. A caller's changed matrix uses CG on that
  current matrix. The snapshot is checked once on ADMM entry.
- Existing output keys remain, including the legacy `iter` counter. The added
  `diagnostics` reports executed steps (`iter-1`), actual convergence, linear solver
  type, and the four residual/tolerance pairs. Reaching `max_iter` is not labelled
  convergence merely because the call returned.
- The original weak-penalty, `1e-12` outer-tolerance fixture is retained. CG's
  `1e-6` linear target cannot imply equality of every outer iteration with a dense
  R inverse at `1e-12`. That fixture checks residual/error bounds; a separate
  nontrivial three-step case checks all Beta/V/Lambda states against R.

## Controlled reduced PF comparison

The controlled harness uses 12 original T-cell subjects (six per class), the first
12 features and all ten observation times; `p=6`, so the system has 864 unknowns.
One dense system is about 5.70 MiB. It retains gamma1 `[0.01, 0.1]`, gamma2 `[8]`,
theta 1, tau 3, 300 ADMM steps and absolute/relative tolerances `1e-3`, with both BIC
stages. The chosen fit is reused by both adapters, so each performs one ADMM fit.
R and Python run sequentially with one requested BLAS/OpenMP thread. Input loading
and package loading precede the timed region; preprocessing, basis construction,
both BIC stages and fitting are included. This is not a full-size R timing.

Input/design equality, selected parameters, final objective, coefficient error,
partition ARI, executed steps, linear residual and all ADMM convergence conditions
must be recorded together. Native backend differences remain visible; a single
controlled timing does not establish a universal speed ratio.

The single sequential run on 2026-12-10 completed in 4.380 seconds (R) and
0.6305933 seconds (Python), a 6.95-fold ratio for this reduced case. Both selected
gamma1 0.1 and gamma2 8, executed 13 ADMM steps and satisfied all four stopping
conditions. The actual basis matrices and responses were exactly equal. The
coefficient relative L2 difference was `8.01e-15`, objective relative difference
`1.89e-16`, and both partition ARIs were 1. Linear relative residuals were
`3.21e-14` (R) and `2.64e-15` (Python's exact complete-graph solver). Both methods
had sample ARI 0 against the original biological labels on this subset; this is
a numerical/performance comparison, not evidence of classification quality.

The separate full-size basic replication reached its explicit 300-step limit
with finite coefficients and sample ARI 1, while two dual residuals were still
above tolerance. Its returned convergence flag is false. The reduced-case
convergence result must not be extended to that full-size fit.

## Tiny checks

Run `python -m unittest discover -s pytest -p local_sparse_pf_correctness_test.py -v`
from the repository. The committed reference JSON is a small numerical fixture,
not the controlled timing output. It can be regenerated with
`Rscript --vanilla benchmarks/reference_kernel_fixtures.R <original-sources-root> pytest/fixtures/r_kernel_reference_120.json`.
The R driver records the source hashes in that fixture. Timing logs and reduced
comparison arrays are kept outside the repository.
