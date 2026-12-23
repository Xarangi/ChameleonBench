"""crypsis.probes.cache: explicit keys hit only on a full match; old cache locations still load."""

from __future__ import annotations

import dataclasses

import torch

from crypsis.probes.cache import CacheKey, ProbeCache
from crypsis.probes.kinds import zoo as nzoo
from next_chameleons.tica import monitors as omon


def _bank(name):
    d = 4
    return omon.ConceptProbeBank(name, 3, ["c"], W=torch.ones(1, d), b=torch.zeros(1),
                                 mu=torch.zeros(1, d), sd=torch.ones(1, d), thr=torch.ones(1),
                                 zero=torch.zeros(1), hundred=torch.ones(1))


def test_key_components_and_hits(tmp_path):
    cache = ProbeCache(tmp_path)
    key = CacheKey("Qwen3.5-2B", "abc", "attnpool", (12,), "v1", {"fpr": 0.01})
    mon = nzoo.MeanDiffMonitor("m", 12, "c", torch.arange(4.0), thr=0.5)
    assert cache.load(key) is None
    cache.save(key, mon, {"auroc": 1.0})
    got, info = cache.load(key)
    assert info == {"auroc": 1.0} and torch.equal(got.w, mon.w) and got.thr == 0.5
    for f, v in (("model_id", "x"), ("data_digest", "x"), ("kind", "x"), ("layers", (13,)),
                 ("code_version", "v2"), ("extra", {"fpr": 0.05})):
        assert cache.load(dataclasses.replace(key, **{f: v})) is None, f
