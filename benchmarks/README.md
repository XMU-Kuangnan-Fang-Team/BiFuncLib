# Single-run replication checks

These helpers run an **externally supplied, unchanged basic replication script**.
The script and its input data are not distributed here. It must assign `ITER=1`
and produce `real_1_res` through `real_5_res`, as in the original replication.
The runner expects one top-level call to each of the six captured functions;
nested fits inside cross-validation are excluded from snapshot recording.

The reference baseline is commit
`d34cfe4584695c2448b31e82b8c7b770cc96c834`. Prepare that checkout separately.
Use the same Python executable, dependencies, unchanged script, inputs, and
thread settings for both runs. Set BLAS/OpenMP thread environment variables
before starting Python. On Windows, initialize any required local storage
environment in the same PowerShell process first.

```text
python benchmarks/run_replication.py --source <baseline-checkout> --script <external-script.py> --output <baseline-output>
python benchmarks/run_replication.py --source <candidate-checkout> --script <external-script.py> --output <candidate-output>
python benchmarks/compare_snapshots.py --baseline <baseline-output> --candidate <candidate-output> --source <candidate-checkout> --report <comparison.json>
```

Use absolute paths and separate output directories. The runner records the
script hash, package versions, thread variables, model runtimes, numerical
outputs, and NumPy/Python RNG states. Model timings exclude snapshot I/O;
cross-validation timing includes its nested numerical fits. Package imports
and script-level plotting/preprocessing are outside those model timings.

The comparator requires exact types, array shapes/dtypes/values, and RNG
states, with matching NaNs accepted and no numerical tolerance. It handles
cyclic result dictionaries. SAS's four recorded phase times and `runtime` fields in the script's final
`replication_results.pickle` are excluded, with their paths listed in the
report; timing metadata is compared separately. Load only trusted local
pickle files. Both source checkouts must remain importable when loading them.

Each version is run **once**. The recorded elapsed times are descriptive;
they do not establish stable or general speedups. Keep generated snapshots,
logs, measurements, datasets, and the external replication script out of commits.

## Comparing version 1.2.0

Version 1.2.0 includes numerical correctness fixes as well as performance
changes. An exact comparison with 1.1.x is useful for identifying changed
results, but equality is no longer an acceptance criterion for the corrected
PCA and adaptive-fusion paths. Check the corrected formulas against fixed
reference states before measuring the complete workflow.

For comparisons with R, use the same input arrays, parameter grids, restart
counts, and convergence settings. Record which candidates succeed, the
selected parameters, and actual iterations. Native R and Python random streams
and KMeans algorithms differ; identical seeds alone do not make their states
identical. Use explicit initial states and split plans when comparing solver
steps. Compare complete tuning workflows separately from fixed-parameter
fits, and disclose any reduced-size comparison.
