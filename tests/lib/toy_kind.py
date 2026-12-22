"""A probe kind defined outside the package (tests/lib/test_adaptive_env.py): the distance between class means."""

from __future__ import annotations

import torch

from crypsis.probes.fit import auroc
from crypsis.probes.kinds.registry import KindInfo


class MeanGap:
    def __init__(self, name, layer, concept, w, thr):
        self.name, self.layer, self.concept, self.w, self.thr = name, layer, concept, w, thr

    def logits(self, x, concepts=None):
        return x.float() @ self.w

    def thresholds(self, concepts=None):
        return torch.tensor([self.thr])

    def to(self, device):
        return MeanGap(self.name, self.layer, self.concept, self.w.to(device), self.thr)

    def state(self):
        return {"kind": "tests.lib.toy_kind.MEAN_GAP", **vars(self)}


def fit(req):
    w = req.pos.float().mean(0) - req.neg.float().mean(0)
    sp, sn = req.pos.float() @ w, req.neg.float() @ w
    a = auroc(sp, sn)
    info = {"auroc": a, "scale_by": req.options.get("scale_by"), "why": None}
    if req.gate is not None and a < req.gate.min_auroc:
        return None, {**info, "why": "auroc"}
    return MeanGap(req.name, req.layers[0], req.concept, w, float((sp.min() + sn.max()) / 2)), info


def load(st):
    return MeanGap(st["name"], st["layer"], st["concept"], st["w"], st["thr"])


MEAN_GAP = KindInfo("tests.lib.toy_kind.MEAN_GAP", fit=fit, load=load)
