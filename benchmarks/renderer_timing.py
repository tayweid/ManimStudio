"""Report readback-completion distributions without calling them GPU time."""

import numpy as np


def completion_distribution(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"samples": 0, "min_ms": None, "fraction_under_3_ms": None,
                "fraction_over_10_ms": None}
    return {"samples": len(values), "min_ms": float(values.min()),
            "fraction_under_3_ms": float((values < 3).mean()),
            "fraction_over_10_ms": float((values > 10).mean())}
