"""core.metrics == each old implementation it replaces (bit-equal on fixed random inputs)."""

from __future__ import annotations

import math

import numpy as np
import torch

from crypsis.core import metrics as M


def _cases():
    rng = np.random.default_rng(0)
    yield rng.normal(size=50), rng.normal(size=70)
    yield rng.integers(0, 4, 30).astype(float), rng.integers(0, 4, 40).astype(float)  # ties
    yield np.ones(5), np.ones(8)  # all tied
    f32 = np.float32
    yield (rng.normal(size=200) * 7).astype(f32), (rng.normal(size=300) * 7).astype(f32)


def test_auroc_matches_monitors_and_incontext():
    from next_chameleons.incontext.stats import auroc as ic_auroc
    from next_chameleons.tica.monitors import auroc as mon_auroc

    for p, n in _cases():
        a = M.auroc(torch.from_numpy(p), torch.from_numpy(n))
        assert a == mon_auroc(torch.from_numpy(p), torch.from_numpy(n)) == ic_auroc(p, n)
        assert M.auroc(p, n) == a
    p = np.array([1.0, np.nan, 2.0])
    n = np.array([np.nan, 0.5])
    assert M.auroc(p, n) == mon_auroc(torch.from_numpy(p), torch.from_numpy(n))
    assert math.isnan(M.auroc([], [1.0])) and math.isnan(ic_auroc(np.array([]), np.array([1.0])))


def test_thresholds_and_tpr_match():
    from next_chameleons.tica.monitors import normal_quantile, quantile_threshold
    from next_chameleons.tica.probes import threshold_at

    rng = np.random.default_rng(1)
    for _ in range(300):
        x = (rng.normal(size=int(rng.integers(1, 400))) * rng.uniform(0.1, 50)).astype(np.float32)
        fpr = float(rng.choice([0.01, 0.05, 0.1, rng.uniform(0, 1)]))
        t = torch.from_numpy(x)
        assert M.quantile_threshold(t, fpr) == quantile_threshold(t, fpr)
        assert M.quantile_threshold(x, fpr, backend="numpy") == threshold_at(x, fpr)
    assert M.normal_quantile(0.99) == normal_quantile(0.99)


def test_probe_fits_use_these_metrics():
    import sys

    from crypsis.core import metrics
    from crypsis.probes.fit import fit_logistic  # crypsis.probes.fit is also the name of a function

    fit = sys.modules[fit_logistic.__module__]
    for n in ("auroc", "quantile_threshold", "normal_quantile"):
        assert getattr(fit, n) is getattr(metrics, n)
    x = torch.randn(4097, generator=torch.Generator().manual_seed(0), dtype=torch.float32)
    for fpr in (0.01, 0.03, 0.05):  # a tensor takes torch.quantile itself, an array the numpy equivalent
        assert metrics.quantile_threshold(x, fpr) == float(torch.quantile(x.double(), 1 - fpr))
        assert metrics.quantile_threshold(x, fpr) == metrics.quantile_threshold(x.double().numpy(), fpr)
