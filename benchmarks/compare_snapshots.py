"""Compare locally generated result snapshots and RNG states exactly."""

import argparse
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

SNAPSHOT_NAMES = (
    "lbm_bifunc",
    "pf_bifunc",
    "sparse_bifunc",
    "sas_bifunc_cv",
    "sas_bifunc",
    "local_bifunc",
)


class ExactComparison:
    def __init__(self):
        self.errors = []
        self.counts = {"arrays": 0, "scalars": 0, "pandas": 0}
        self.excluded_runtime_paths = []
        self.seen = set()

    def compare(self, a, b, path, exclude_runtime=False):
        if type(a) is not type(b):
            self.errors.append(f"{path}: type {type(a)} != {type(b)}")
            return
        # LBM's selected dictionary can occur inside its own allRes list.
        # Track object pairs, not just one side, so a repeated reference does
        # not hide a comparison against a different candidate object.
        pair = (id(a), id(b))
        recursive = isinstance(a, (dict, list, tuple, np.ndarray)) or hasattr(
            a, "__dict__"
        )
        if recursive:
            if pair in self.seen:
                return
            self.seen.add(pair)

        if isinstance(a, np.ndarray):
            self.counts["arrays"] += 1
            if a.shape != b.shape or a.dtype != b.dtype:
                self.errors.append(f"{path}: shape/dtype differs")
            elif a.dtype.hasobject:
                for index, (x, y) in enumerate(zip(a.flat, b.flat)):
                    self.compare(x, y, f"{path}[{index}]", exclude_runtime)
            else:
                # Strings and booleans do not support floating-point NaN
                # diagnostics; equality must still work for those dtypes.
                equal_nan = a.dtype.kind in "fcMm"
                if not np.array_equal(a, b, equal_nan=equal_nan):
                    self.errors.append(f"{path}: arrays differ")
        elif isinstance(a, (pd.DataFrame, pd.Series, pd.Index)):
            self.counts["pandas"] += 1
            try:
                if isinstance(a, pd.DataFrame):
                    pd.testing.assert_frame_equal(
                        a,
                        b,
                        check_exact=True,
                        check_index_type=True,
                        check_column_type=True,
                    )
                elif isinstance(a, pd.Series):
                    pd.testing.assert_series_equal(
                        a, b, check_exact=True, check_index_type=True
                    )
                else:
                    pd.testing.assert_index_equal(a, b, exact=True)
            except AssertionError as error:
                self.errors.append(f"{path}: pandas object differs: {error}")
        elif isinstance(a, dict):
            if a.keys() != b.keys():
                self.errors.append(f"{path}: dictionary keys differ")
            for key in a:
                if key not in b:
                    continue
                key_path = f"{path}.{key}"
                phase_names = {
                    "initialization_seconds",
                    "solver_seconds",
                    "postprocess_seconds",
                    "total_seconds",
                }
                if (
                    key == "timings"
                    and isinstance(a[key], dict)
                    and isinstance(b[key], dict)
                    and set(a[key]) == phase_names == set(b[key])
                ):
                    for side in (a[key], b[key]):
                        if not all(
                            isinstance(value, (float, int))
                            and np.isfinite(value)
                            and value >= 0
                            for value in side.values()
                        ):
                            self.errors.append(
                                f"{key_path}: invalid phase times"
                            )
                    self.excluded_runtime_paths.append(key_path)
                    continue
                if exclude_runtime and key == "runtime":
                    self.excluded_runtime_paths.append(key_path)
                    continue
                self.compare(a[key], b[key], key_path, exclude_runtime)
        elif isinstance(a, (list, tuple)):
            if len(a) != len(b):
                self.errors.append(f"{path}: length differs")
            for index, (x, y) in enumerate(zip(a, b)):
                self.compare(x, y, f"{path}[{index}]", exclude_runtime)
        elif isinstance(a, (set, frozenset)):
            if a != b:
                self.errors.append(f"{path}: membership differs")
        elif hasattr(a, "__dict__"):
            self.compare(vars(a), vars(b), path, exclude_runtime)
        else:
            self.counts["scalars"] += 1
            try:
                same = bool(a == b)
                if not same and isinstance(a, (float, complex, np.inexact)):
                    same = bool(np.isnan(a) and np.isnan(b))
            except (TypeError, ValueError):
                same = False
            if not same:
                self.errors.append(f"{path}: {a!r} != {b!r}")


def load_pickle(path):
    # Only use trusted snapshots produced locally by run_replication.py.
    with path.open("rb") as stream:
        return pickle.load(stream)


def build_report(baseline, candidate):
    comparison = ExactComparison()
    old_meta = json.loads((baseline / "metadata.json").read_text())
    new_meta = json.loads((candidate / "metadata.json").read_text())
    for key in ("script_sha256", "python", "versions", "threads"):
        if (
            key not in old_meta
            or key not in new_meta
            or old_meta[key] != new_meta[key]
        ):
            comparison.errors.append(f"metadata.{key}: missing or differs")
    for metadata in (old_meta, new_meta):
        if metadata.get("iterations", 1) != 1:
            comparison.errors.append("metadata.iterations: expected ITER=1")
    for name in SNAPSHOT_NAMES:
        # Keep each independently unpickled graph alive only for this call.
        # Its ids can be reused after collection, so reset pair tracking.
        comparison.seen.clear()
        comparison.compare(
            load_pickle(baseline / (name + ".pickle")),
            load_pickle(candidate / (name + ".pickle")),
            name,
        )
    comparison.seen.clear()
    comparison.compare(
        load_pickle(baseline / "replication_results.pickle"),
        load_pickle(candidate / "replication_results.pickle"),
        "replication_results",
        exclude_runtime=True,
    )
    old_times = json.loads((baseline / "model_timings.json").read_text())
    new_times = json.loads((candidate / "model_timings.json").read_text())
    timings = {}
    for name in SNAPSHOT_NAMES:
        before, after = old_times[name], new_times[name]
        timings[name] = {
            "baseline_seconds": before,
            "optimized_seconds": after,
            "speedup": before / after if after > 0 else None,
        }
    return {
        "exact_match": not comparison.errors,
        "counts": comparison.counts,
        "errors": comparison.errors,
        "excluded_runtime_paths": comparison.excluded_runtime_paths,
        "timings": timings,
        "replications_per_version": 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    report = build_report(args.baseline.resolve(), args.candidate.resolve())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(not report["exact_match"])


if __name__ == "__main__":
    main()
