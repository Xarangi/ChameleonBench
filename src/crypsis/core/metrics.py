# ruff: noqa: E501
"""Detection metrics: AUROC, fixed-FPR thresholds, TPR at a threshold / FPR, bootstrap and cluster CIs.

One implementation per quantity, each reproducing an existing tica / script implementation exactly
(the docstring names it; tests/lib/test_core_metrics_equiv.py checks it). Numpy only; torch tensors
are accepted (detached, cast to float64) and torch is imported only by normal_quantile.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np


def _f64(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):  # torch tensor
        x = x.detach().double().flatten().cpu().numpy()
    return np.asarray(x, dtype=np.float64).ravel()


def auroc(pos: Any, neg: Any) -> float:
    """Mann-Whitney AUROC, ties counted as half (average ranks); NaN if either side is empty.

    == tica.monitors.auroc (bit-equal, including its NaN handling: NaNs share one average rank) and
    == incontext.stats.auroc (used by tica.probes) on finite inputs.
    """

    p, n = _f64(pos), _f64(neg)
    if not len(p) or not len(n):
        return float("nan")
    v = np.concatenate([p, n])
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v))
    ranks[order] = np.arange(1, len(v) + 1)
    _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[: len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def _fma(x: float, y: float, z: float) -> float:
    """x * y + z with one rounding (exact rational arithmetic, then round-to-nearest)."""

    return float(Fraction(x) * Fraction(y) + Fraction(z))


def quantile_threshold(scores: Any, fpr: float, *, backend: str = "torch") -> float:
    """The (1 - fpr) quantile of negative scores, linear interpolation; detection is `score > thr`.

    backend="torch": == tica.monitors.quantile_threshold (`torch.quantile(x.double(), 1 - fpr)`, used
    by probe_zoo / adaptive / evdet / evasion_detector), reproduced bit-exactly in float64 including
    torch's fused multiply-add lerp. backend="numpy": == tica.probes.threshold_at
    (`np.quantile(scores, 1 - fpr)` in the input's own dtype). NaN if any score is NaN.
    """

    q = 1.0 - fpr
    if backend == "torch" and hasattr(scores, "detach"):  # a tensor: the op itself, on its own device
        import torch

        return float(torch.quantile(scores.detach().double(), q))
    if backend == "numpy":
        return float(np.quantile(np.asarray(scores), q))
    if backend != "torch":
        raise ValueError(f"backend must be 'torch' or 'numpy', not {backend!r}")
    s = np.sort(_f64(scores))
    if not len(s):
        raise ValueError("quantile_threshold of an empty score set")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"fpr must be in [0, 1], got {fpr}")
    if np.isnan(s).any():
        return float("nan")
    rank = q * (len(s) - 1)
    lo, hi = int(rank), math.ceil(rank)
    w, a, b = rank - lo, float(s[lo]), float(s[hi])
    if abs(w) < 0.5:
        return _fma(w, b - a, a)
    return _fma(-(b - a), 1.0 - w, b)


def normal_quantile(q: float) -> float:
    """Standard normal inverse CDF. == tica.monitors.normal_quantile (torch float64 icdf); falls back
    to statistics.NormalDist when torch is absent (may differ in the last bits)."""

    try:
        import torch
    except ImportError:  # pragma: no cover - torch is installed wherever training runs
        from statistics import NormalDist

        return NormalDist().inv_cdf(q)
    return float(torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(q, dtype=torch.float64)))


# ----------------------------------------------------------------------------------- intervals


def _round(x: float, nd: int | None) -> float:
    return x if nd is None else round(x, nd)
