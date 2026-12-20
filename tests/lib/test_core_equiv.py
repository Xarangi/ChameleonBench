# ruff: noqa: E501
"""Equivalence of crypsis.core.metrics against the tica / incontext code."""

from __future__ import annotations

import numpy as np
import torch

from crypsis.core import metrics
from next_chameleons.incontext import stats
from next_chameleons.tica import monitors


def test_auroc_threshold():
    rng = np.random.default_rng(0)
    cases = [(rng.normal(size=50), rng.normal(0.5, 1, size=70)),
             (rng.integers(0, 4, 40).astype(float), rng.integers(0, 4, 30).astype(float))]
    for p, n in cases:
        old = monitors.auroc(torch.tensor(p), torch.tensor(n))
        assert metrics.auroc(p, n) == old
        assert metrics.auroc(p, n) == stats.auroc(p, n)
        for fpr in (0.01, 0.05, 0.3):
            assert metrics.quantile_threshold(n, fpr) == monitors.quantile_threshold(torch.tensor(n), fpr)
