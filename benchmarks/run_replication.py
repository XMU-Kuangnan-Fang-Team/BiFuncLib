"""Run an externally supplied ITER=1 script and capture results and RNG states."""

import argparse
import ast
import functools
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import random
import runpy
import sys
import time

CAPTURE_FUNCTIONS = (
    ("lbm_bifunc", "lbm_bifunc"),
    ("pf_bifunc", "pf_bifunc"),
    ("sparse_bifunc", "sparse_bifunc"),
    ("sas_bifunc", "sas_bifunc_cv"),
    ("sas_bifunc", "sas_bifunc"),
    ("local_bifunc", "local_bifunc"),
)
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def validate_script(script):
    source = script.read_bytes()
    tree = ast.parse(source.decode("utf-8-sig"), filename=str(script))
    iterations = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and any(
            isinstance(target, ast.Name) and target.id == "ITER"
            for target in node.targets
        )
    ]
    if iterations != [1]:
        raise ValueError("The external script must assign ITER=1 exactly once")
    return hashlib.sha256(source).hexdigest()


def run(source, script, output):
    # Resolve all paths before changing the working directory.
    source, script, output = (
        Path(path).resolve() for path in (source, script, output)
    )
    script_hash = validate_script(script)
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(output)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(output / "mpl-cache"))
    sys.path.insert(0, str(source))

    import numpy as np
    import BiFuncLib
    from threadpoolctl import threadpool_info

    package_path = Path(BiFuncLib.__file__).resolve()
    if not package_path.is_relative_to(source / "BiFuncLib"):
        raise RuntimeError("BiFuncLib was not imported from --source")

    timings = {}
    call_counts = {}
    active_depth = 0

    def capture(module_name, function_name):
        module = importlib.import_module("BiFuncLib." + module_name)
        original = getattr(module, function_name)

        @functools.wraps(original)
        def measured(*call_args, **kwargs):
            nonlocal active_depth
            # CV calls the fitting function internally. Snapshot I/O belongs
            # outside the timed outer call, never inside a nested fitting call.
            if active_depth:
                return original(*call_args, **kwargs)
            call_counts[function_name] = call_counts.get(function_name, 0) + 1
            if call_counts[function_name] != 1:
                raise RuntimeError(
                    f"Expected one top-level call to {function_name} for ITER=1"
                )
            print(f"START {function_name}", flush=True)
            start = time.perf_counter()
            active_depth += 1
            try:
                result = original(*call_args, **kwargs)
            finally:
                active_depth -= 1
            elapsed = time.perf_counter() - start
            timings[function_name] = elapsed
            snapshot = {
                "result": result,
                "numpy_rng": np.random.get_state(),
                "python_rng": random.getstate(),
            }
            with (output / (function_name + ".pickle")).open("wb") as stream:
                pickle.dump(snapshot, stream, protocol=5)
            (output / "model_timings.json").write_text(
                json.dumps(timings, indent=2), encoding="utf-8"
            )
            print(f"END {function_name}: {elapsed:.6f}s", flush=True)
            return result

        setattr(module, function_name, measured)

    for module_name, function_name in CAPTURE_FUNCTIONS:
        capture(module_name, function_name)

    versions = {}
    for name in (
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "genetlib",
        "networkx",
        "seaborn",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    metadata = {
        "source": str(source),
        "imported_package": str(package_path),
        "python": sys.version,
        "versions": versions,
        "script_sha256": script_hash,
        "threads": {key: os.environ.get(key) for key in THREAD_VARIABLES},
        "threadpools": threadpool_info(),
        "source_file_sha256": {
            path.relative_to(source)
            .as_posix(): hashlib.sha256(path.read_bytes())
            .hexdigest()
            for path in sorted((source / "BiFuncLib").glob("*.py"))
        },
        "iterations": 1,
    }
    metadata_path = output / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)
    namespace = runpy.run_path(str(script), run_name="__main__")
    if namespace.get("ITER") != 1:
        raise RuntimeError("Only the single-run ITER=1 replication is allowed")
    expected_calls = {name: 1 for _, name in CAPTURE_FUNCTIONS}
    if call_counts != expected_calls:
        raise RuntimeError(f"Missing top-level model calls: {call_counts}")
    with (output / "replication_results.pickle").open("wb") as stream:
        pickle.dump(
            {
                f"real_{index}_res": namespace[f"real_{index}_res"][0]
                for index in range(1, 6)
            },
            stream,
            protocol=5,
        )
    metadata["captured_calls"] = call_counts
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("REPLICATION COMPLETED: ITER=1", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.script, args.output)


if __name__ == "__main__":
    main()
