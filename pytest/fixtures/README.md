# Numerical reference fixtures

These small deterministic fixtures exercise formulas and fixed solver states;
they are not repeated simulation or complete-model benchmarks.

- `generate_lbm_alignment.R` reads an external directory containing the
  original funLBM R source and writes the requested JSON file. The reference
  was generated with R 4.3.2 and fda 6.1.8. B-spline Gram entries use separate
  high-accuracy integration; Fourier PCA and conditional calculations use
  fixed coefficients and groups.
- `sas_r_reference.R <output-directory>` uses sasfunclust 1.0.0 to export
  fixed initialization and individual E/M-step and likelihood calculations.
  It does not run a complete SAS fit or cross-validation.
- `r_kernel_reference_120.json` contains small reference calculations for
  penalized-fusion, local-clustering, and sparse-clustering kernels.

The Python tests consume these checked-in numeric fixtures without requiring
R. Supply the original reference implementations and matching R dependencies
only when regenerating them.
