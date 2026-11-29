"""Latency statistics used everywhere in Day 17 (eval report, benchmark, dashboard).

percentile(): linear interpolation between closest ranks (the same definition as numpy's default "linear" method):
    rank = (p / 100) * (n - 1); value = x[floor] + (x[ceil] - x[floor]) * fraction
With n = 30 samples, p95 lies between the 28th and 29th smallest values (rank 27.55, 0-based). That is meaningful but
sensitive to one or two slow requests, which is why the report also gives p50, the mean and the full distribution.
"""

from __future__ import annotations

import math


def percentile(values, p: float) -> float | None:
    xs = sorted(float(v) for v in values)
    if not xs:
        return None
    rank = (p / 100) * (len(xs) - 1)
    lo, hi = math.floor(rank), math.ceil(rank)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (rank - lo), 1)


def summary(values) -> dict:
    xs = sorted(float(v) for v in values)
    if not xs:
        return {"n": 0}
    return {
        "n": len(xs),
        "mean": round(sum(xs) / len(xs), 1),
        "p50": percentile(xs, 50),
        "p95": percentile(xs, 95),
        "min": round(xs[0], 1),
        "max": round(xs[-1], 1),
    }
