import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from BiFuncLib.pf_bifunc import pf_bifunc


def test_pf_grid_selected_fit_matches_direct_fit():
    """Reusing a grid fit must preserve the complete selected ADMM result."""
    times = np.arange(1, 9)
    t = (times - 1) / (len(times) - 1)
    samples = []
    for subject in range(4):
        samples.append(
            pd.DataFrame(
                {
                    "time": times,
                    "measurement": subject,
                    "x1": np.sin(2 * np.pi * t) + 0.25 * subject,
                    "x2": np.cos(np.pi * t) + 0.1 * subject * t,
                    "x3": np.sin(np.pi * t) + 0.2 * (subject % 2),
                }
            )
        )
    data = pd.concat(samples, ignore_index=True)
    gamma1 = [0.05, 0.2]
    gamma2 = [0.02, 0.4]
    common = {"nknots": 1, "order": 3, "max_iter": 3}

    try:
        selected = pf_bifunc(
            data.copy(), gamma1=gamma1, gamma2=gamma2, opt=True, **common
        )
        direct = pf_bifunc(
            data.copy(),
            gamma1=selected["opt_gamma1"],
            gamma2=selected["opt_gamma2"],
            opt=False,
            **common,
        )
        public_keys = {
            "sample number",
            "feature number",
            "Beta",
            "V1",
            "V2",
            "Lambda1",
            "Lambda2",
            "iter",
            "nknots",
            "order",
            "sample cluster",
            "feature cluster",
        }
        assert public_keys <= selected.keys()
        assert public_keys <= direct.keys()
        assert selected["opt_gamma1"] in gamma1
        assert selected["opt_gamma2"] in gamma2
        assert direct["gamma1"] == selected["opt_gamma1"]
        assert direct["gamma2"] == selected["opt_gamma2"]
        for key in ("Beta", "V1", "V2", "Lambda1", "Lambda2", "iter"):
            assert np.array_equal(np.asarray(selected[key]), np.asarray(direct[key])), key
        assert selected["sample cluster"] == direct["sample cluster"]
        assert selected["feature cluster"] == direct["feature cluster"]
    finally:
        plt.close("all")
