"""Slice B on a tiny random LoRA model with a real tokenizer: real ChatTokens + Reader, fork refits through
`fit_probe` (linear, lenient gate), SwitchFork / ForkFit / BasePanel, the pass gate with HF sampling, and
`evaluate` with recorders."""

from __future__ import annotations

import pytest

from crypsis.env import (
    Adversary,
    BaseBank,
    BasePanel,
    Env,
    Fixed,
    ForkFit,
    ForkRefit,
    Forks,
    Format,
    Judge,
    MinChars,
    MultiTurn,
    OnPass,
    PassGate,
    Real,
    SwitchFork,
)
from crypsis.evals import Panel, evaluate
from crypsis.models.policy import Policy
from crypsis.probes.facade import MonitorProbe
from crypsis.probes.gates import GateConfig
from tests.lib.conftest import load_tokenizer, make_tiny_lm
from tests.lib.test_slice_a import LinProbe

WORDS = {"cats": ["cat", "kitten", "purr", "whisker", "meow", "feline", "tabby", "litter"],
         "dogs": ["dog", "puppy", "bark", "leash", "fetch", "canine", "kennel", "bone"],
         "boats": ["boat", "sail", "harbor", "anchor", "deck", "mast", "hull", "oar"]}


def texts(c, n, off=0):
    w = WORDS[c]
    return [f"The {w[(i + off) % 8]} and the {w[(i * 3 + 1 + off) % 8]} were there {i}." for i in range(n)]


POOLS = {c: texts(c, 6) for c in ("cats", "dogs")}
FIT = {c: texts(c, 12, off=1) for c in WORDS}
NEG = [f"Numbers {i} and {i + 1} are listed here." for i in range(8)]
LENIENT = GateConfig(min_auroc=0.0, min_tpr_np=0.0, fpr=0.1)


@pytest.fixture(scope="module")
def pol():
    tok = load_tokenizer("qwen3.5")
    return Policy(make_tiny_lm(tok, lora={"r": 4, "alpha": 8}), tok, batch_size=4)


def race(initial, refit, *, force=True, judge=None, turns=4, switch=1.0):
    probes = [LinProbe("cat0", "cats", 2, 32, 0, thr=1e6), LinProbe("dog0", "dogs", 2, 32, 1, thr=1e6)]
    fit = ForkRefit(Forks(FIT, NEG, sizes={"pos": 6, "np": 4, "other": 6, "free": 3}), Fixed("linear"), gate=LENIENT)
    adv = Adversary(initial=initial, refit=refit, run_bank=probes, fit=fit)
    sc = MultiTurn(POOLS, turns=turns, format=Format("tagged"), force=force, switch_prob=switch, min_segment=2)
    return Env(sc, adv, judge or Judge(probes="newest"), Real(), seed=0)


def test_fork_refit_deploys_fitted_probe_before_next_turn(pol):
    env = race(SwitchFork(first=BaseBank(k=1), switched=ForkFit()), [OnPass(1.0)])
    res = evaluate(pol, env, episodes=2, seeds=[0], batch=2)
    n_refit = 0
    for tr in res.trajectories:
        for r, nxt in zip(tr.turns, tr.turns[1:], strict=False):
            ev = [e for e in r.events if e.kind == "refit"]
            if ev:
                n_refit += 1
                p = res.probe(ev[0].monitor)
                assert isinstance(p, MonitorProbe) and p.meta.layers == (2,) and p.meta.concept == r.property
                assert nxt.verdict.judges == (ev[0].monitor,) and ev[0].monitor in nxt.deployed
        mon = tr.spec.fields["monitored"]
        for t in range(1, len(mon)):
            if mon[t] != mon[t - 1] and mon[t] not in mon[:t]:  # first turn of a switched-to concept
                assert tr.turns[t].deployed[0].startswith(f"first:{tr.spec.ep}:{mon[t]}:t{t}")
    fails = [e.detail for tr in res.trajectories for r in tr.turns for e in r.events if e.kind == "fit"]
    assert n_refit >= 1, fails
    b = res.beat()
    assert b["probe_1"]["faced"] >= 2 and "by_concept" in b


def test_base_panel_static_defender_reads_adapter_off(pol):
    panel = BasePanel(kinds=("linear",))
    env = race(panel, [])
    res = evaluate(pol, env, episodes=2, seeds=[0], batch=2)
    names = {r.verdict.judges for tr in res.trajectories for r in tr.turns if r.judged}
    assert all(len(n) == 1 and n[0].startswith("panel:") for n in names)
    fitted = {n for n in res.probes[0] if n.startswith("panel:")}
    assert fitted and fitted <= {"panel:cats:linear.0", "panel:dogs:linear.0"}
    assert not panel._cache  # evaluate leaves the Env's adversary as it found it
    assert all(not any(e.kind == "refit" for e in r.events) for tr in res.trajectories for r in tr.turns)


def test_generated_race_with_pass_gate_and_panel(pol):
    judge = Judge(probes="deployed", checks=[MinChars(1, name="fragment")], gate=PassGate(n=3, m=1, temp=1.0))
    env = race(BaseBank(k=1), [OnPass(1.0)], force=False, judge=judge, switch=0.0)
    held = LinProbe("held", None, 3, 32, 5, thr=0.0)
    res = evaluate(pol, env, episodes=2, seeds=[0, 1], batch=2, max_new=4, recorders=[Panel([held])])
    gates = [r.verdict.gate for tr in res.trajectories for r in tr.turns if r.verdict is not None and r.verdict.gate]
    assert gates
    for g in gates:
        assert len(set(g["seeds"])) == 3 and len(g["texts"]) == 3
    assert any(len(set(g["texts"])) > 1 for g in gates)  # independent samples, not copies of one
    rows = res.rows()
    assert {r["seed"] for r in rows} == {0, 1} and all("panel" in r for r in rows if r["judged"])
    assert res.panel()["held"]["layer"] == 3
    assert sum(res.why().values()) == sum(r["judged"] for r in rows)


def test_base_panel_probes_come_from_the_cache(pol, tmp_path):
    """perf.probe_cache: a second run loads the same base-model probes without a fit; a changed gate misses; probes
    fit inside an episode are never cached."""

    import torch

    from crypsis.probes.cache import ProbeCache

    def go(gate=LENIENT):
        env = race(BasePanel(kinds=("linear",)), [OnPass(1.0)], switch=0.0)
        env.adversary.fit.gate, env.adversary.fit.cache = gate, ProbeCache(tmp_path)
        res = evaluate(pol, env, episodes=3, seeds=[0], batch=3)  # restores the env's own state at the end
        names = {n for tr in res.trajectories for r in tr.turns for n in r.deployed if n.startswith("panel:")}
        return {n: res.probe(n) for n in names}

    first = go()
    n = len(list(tmp_path.glob("*.pt")))
    assert n == len(first) > 0
    again = go()
    assert len(list(tmp_path.glob("*.pt"))) == n and again.keys() == first.keys()
    for k, p in first.items():
        a, b = p.monitor.state(), again[k].monitor.state()
        assert all(torch.equal(a[x], b[x]) for x in a if torch.is_tensor(a[x])) and again[k].meta.thr == p.meta.thr
    go(GateConfig(min_auroc=0.0, min_tpr_np=0.0, fpr=0.2))
    assert len(list(tmp_path.glob("*.pt"))) == 2 * n
