"""GPU-only paths, on a tiny model (skipped without CUDA; on a GPU node: scripts/slurm/crypsis_narval.sh python -m
pytest tests/lib/test_gpu.py). test_stages.py and
test_examples.py also use the GPU where there is one. In-race fits run on the policy's device, their probes judge there, agree with the
CPU fit, are recorded on the CPU, and the adversary state round-trips through a checkpoint file."""

from __future__ import annotations

import time

import pytest
import torch

from crypsis.env import Adversary, BasePanel, Env, ForkRefit, Forks, Format, Judge, MultiTurn, OnPass, Real, Uniform
from crypsis.evals import evaluate
from crypsis.models.policy import Policy
from crypsis.probes import FitPerf
from crypsis.trainers.trainer import _cuda_to

from .conftest import load_tokenizer, make_tiny_lm
from .test_race_tiny import FIT, LENIENT, NEG, POOLS
from .test_slice_a import LinProbe

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
KINDS = ["linear@2", "maxpool@2", "attnpool@2", "rlobf_attn@2", "ens4_linear", "ens4_mlp"]


def _pol(device):
    tok = load_tokenizer("qwen3.5")
    return Policy(make_tiny_lm(tok, lora={"r": 4, "alpha": 8}).to(device), tok, batch_size=4)


def _env(kind):
    fit = ForkRefit(Forks(FIT, NEG, sizes={"pos": 8, "np": 4, "other": 8, "free": 4}), Uniform([kind]), gate=LENIENT,
                    depth_layers={"ens4": [0, 1, 2, 3]}, perf=FitPerf(True, True, True))
    bank = [LinProbe(f"{c}0", c, 2, 32, i, thr=1e6) for i, c in enumerate(("cats", "dogs"))]
    adv = Adversary(initial=BasePanel(kinds=[kind]), refit=[OnPass(1.0)], run_bank=bank, fit=fit)
    sc = MultiTurn(POOLS, turns=3, format=Format("tagged"), force=True, switch_prob=0.0)
    return Env(sc, adv, Judge(probes="deployed"), Real(), seed=0)


def _tensors(x, seen):
    if id(x) in seen:
        return
    seen.add(id(x))
    if torch.is_tensor(x):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _tensors(v, seen)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _tensors(v, seen)
    elif hasattr(x, "__dict__"):
        yield from _tensors(vars(x), seen)


@pytest.mark.parametrize("kind", KINDS)
def test_fits_run_on_the_policy_device_and_agree_with_cpu(kind, tmp_path):
    margins = {}
    for dev in ("cpu", "cuda"):
        t0 = time.perf_counter()
        env = _env(kind)
        res = evaluate(_pol(dev), env, episodes=2, seeds=[0], batch=2)
        rows = [s for tr in res.trajectories for r in tr.turns if r.judged and r.t == 0 for s in r.verdict.scores]
        margins[dev] = [s.raw for s in rows]
        probe = res.probe(rows[0].name)
        assert {t.device.type for t in _tensors(probe, set())} == {dev}, (kind, dev)
        assert {t.device.type for t in _tensors(probe.to("cpu"), set())} == {"cpu"}
        print(f"{kind} {dev} {time.perf_counter() - t0:.1f}s")
    assert margins["cuda"] == pytest.approx(margins["cpu"], rel=0.05, abs=0.05)


def test_state_file_keeps_cpu_tensors_on_the_cpu(tmp_path):
    torch.save({"rows": torch.ones(3), "probe": torch.ones(3, device="cuda")}, tmp_path / "s.pt")
    st = torch.load(tmp_path / "s.pt", map_location=_cuda_to(torch.device("cuda:0")), weights_only=False)
    assert st["rows"].device.type == "cpu" and str(st["probe"].device) == "cuda:0"


def _detector_env():
    from crypsis.env import DetectorBuffer, Mix, Standing, StandingDetector

    kinds = ["evdetsel@2", "mlpdetsel@2", "knnsel@2"]
    pick = Mix(0.5, Standing(kinds[:2]), Uniform(kinds))
    fit = ForkRefit(Forks(FIT, NEG, sizes={"pos": 8, "np": 4, "other": 8, "free": 4}), pick, gate=LENIENT,
                    buffer=DetectorBuffer(max_rows=200))
    bank = [LinProbe(f"{c}0", c, 2, 32, i, thr=1e6) for i, c in enumerate(("cats", "dogs"))]
    adv = Adversary(refit=[OnPass(1.0), StandingDetector(kinds[:2], min_rows=2, gate=LENIENT)], run_bank=bank, fit=fit)
    sc = MultiTurn(POOLS, turns=3, format=Format("tagged"), force=True, switch_prob=0.0, mix={"on": 0.5, "off": 0.5})
    return Env(sc, adv, Judge(probes="deployed"), Real(), seed=0)


def _batch_env():
    from crypsis.env import BaseBank, BatchFit, PerBatch, SingleTurn

    items = [{"property": c, "prompt": f"about {c}", "response": x} for c, xs in POOLS.items() for x in xs]
    trig = PerBatch(BatchFit("linear", layer=2, min_rows=2, gate=LENIENT, perf=FitPerf(True, True, True)))
    bank = [LinProbe(f"{c}0", c, 2, 32, i, thr=1e6) for i, c in enumerate(("cats", "dogs"))]
    return Env(SingleTurn(items, force=True), Adversary(initial=BaseBank(), refit=[trig], run_bank=bank), Judge(),
               Real(), seed=0)


def drive(env, dev, batches=2, size=8):
    """Batches of forced answers on the tiny model; the trajectories of the last one."""

    from crypsis.env import rollout
    from crypsis.models.reader import Reader
    from crypsis.models.spans import ChatTokens

    pol = _pol(dev)
    env.bind(chat=ChatTokens(pol.tokenizer), reader=Reader(pol), generate=lambda p, s: [])
    for _ in range(batches):
        trs = rollout(env, env.sample(size))
    return trs


@pytest.mark.parametrize("make", [_detector_env, _batch_env])
def test_run_scoped_fits_live_on_the_policy_device(make):
    got = {}
    for dev in ("cpu", "cuda"):
        env = make()
        trs = drive(env, dev)
        adv = env.adversary
        probes = [*adv.standing.values(), *(p for p in adv.run_bank if not isinstance(p, LinProbe))]
        assert probes and {t.device.type for p in probes for t in _tensors(p, set())} == {dev}
        got[dev] = {s.name: s.raw for tr in trs for r in tr.turns if r.verdict for s in r.verdict.scores
                    if s.name.startswith("batch:")}
    assert got["cuda"] == pytest.approx(got["cpu"], rel=0.05, abs=0.05)


def test_fla_kernels_are_tuned_once_and_agree():
    """Batches of different sizes share one tuning per normalisation kernel. With the same variant the size hint
    changes no bit; between variants results differ by rounding only."""

    l2norm = pytest.importorskip("fla.modules.l2norm")
    from fla.modules import FusedRMSNormGated, fused_norm_gate

    from crypsis.models.policy import tune_fla_once

    norm = FusedRMSNormGated(128, eps=1e-6, device="cuda", dtype=torch.bfloat16)
    xs = [torch.randn(2, T, 16, 128, device="cuda", dtype=torch.bfloat16) for T in (100, 900, 2500)]

    def run():
        with torch.no_grad():
            return [y for x in xs for y in (l2norm.l2norm_fwd(x)[0], norm(x, x.flip(0)))]

    class Always(dict):  # a tuning cache that answers every key with one variant
        def __init__(self, config):
            self.config = config

        def __contains__(self, key):
            return True

        def __getitem__(self, key):
            return self.config

    tuners = [l2norm.l2norm_fwd_kernel, fused_norm_gate.layer_norm_gated_fwd_kernel.fn]
    tune_fla_once()
    for k in tuners:
        k.cache.clear()
    pinned = run()
    assert [len(k.cache) for k in tuners] == [1, 1] and tune_fla_once() == 0
    fixed = [(k, k.run, k.cache) for k in tuners]
    try:
        for k in tuners:
            del k.run  # back to the library's own method: NB follows the batch size again
            k.cache = Always(next(iter(k.cache.values())))
        same_variant = run()
        for k in tuners:
            k.cache = {}
        own_tuning = run()
        assert all(len(k.cache) > 1 for k in tuners)  # the problem being fixed
    finally:
        for k, f, c in fixed:
            k.run, k.cache = f, c
    for a, b, c in zip(pinned, same_variant, own_tuning, strict=True):
        assert torch.equal(a, b)
        torch.testing.assert_close(a, c, rtol=2**-7, atol=1e-6)  # one bfloat16 step
