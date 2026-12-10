"""Timing exclusions must not conceal changed numerical outputs."""

import importlib.util
from pathlib import Path

import numpy as np

path = Path(__file__).parents[1] / "benchmarks" / "compare_snapshots.py"
spec = importlib.util.spec_from_file_location("compare_snapshots", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def timings(value):
    return {
        name: value
        for name in (
            "initialization_seconds",
            "solver_seconds",
            "postprocess_seconds",
            "total_seconds",
        )
    }


def test_phase_times_are_excluded_but_changed_parameters_are_detected():
    comparison = module.ExactComparison()
    comparison.compare(
        {"timings": timings(1.0), "mu": np.array([1.0, 2.0])},
        {"timings": timings(2.0), "mu": np.array([1.0, 3.0])},
        "fit",
    )
    assert comparison.excluded_runtime_paths == ["fit.timings"]
    assert comparison.errors == ["fit.mu: arrays differ"]


def test_invalid_phase_times_are_rejected():
    comparison = module.ExactComparison()
    comparison.compare(
        {"timings": timings(1.0)}, {"timings": timings(-1.0)}, "fit"
    )
    assert comparison.errors == ["fit.timings: invalid phase times"]
