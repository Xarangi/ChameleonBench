"""models.depth: the detrace in-range ensemble kinds scale with depth exactly as detrace's set_zoo_depth."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from crypsis.models.depth import ZooLayers

ORACLE = "/project/aip-rrabba/sneheel/crypsis/oracles/detrace-531f65f/src"
KINDS = ("ens8in_linear", "ens8in_mlp", "spread5in_linear", "nc_ens8in_tok", "bailey_ensin_tok",
         "bailey_ensin_tok_max", "ens8_linear", "bailey_ens_tok_max")
DEPTHS = (24, 32, 36, 42, 48)

SCRIPT = """
import json, sys
from next_chameleons.tica import probe_zoo as pz
out = {}
for d in %r:
    pz.set_zoo_depth(d)
    out[d] = {k: pz.kind_layers(k, 5) for k in %r}
print(json.dumps(out))
""" % (DEPTHS, KINDS)


@pytest.mark.skipif(not os.path.isdir(ORACLE), reason="detrace oracle export not present")
def test_in_range_kinds_scale_like_detrace():
    env = dict(os.environ, PYTHONPATH=ORACLE)
    res = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, env=env, check=True)
    ref = json.loads(res.stdout.strip().splitlines()[-1])
    for d in DEPTHS:
        zl = ZooLayers.for_depth(d)
        for k in KINDS:
            assert zl.kind_layers(k, 5) == ref[str(d)][k], (d, k)
