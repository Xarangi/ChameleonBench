"""Research side of test_step_equiv.py: one real ``AdaptiveSupervisedTrainer.step()`` (research source on
PYTHONPATH) on the episodes, monitors, capability samples and weights dumped by the crypsis side.

Only the data-producing calls are replaced (rollout, sampler, panel-anchor fits, fork construction, generation);
targets, reference passes, losses, normalisers, clipping and the optimizer step are the research code.
Usage: step_equiv_worker.py IN.pt OUT.pt"""

from __future__ import annotations

import sys
import tempfile
from types import SimpleNamespace as NS

import torch

D = torch.load(sys.argv[1], weights_only=False)

from next_chameleons.tica import objectives as O  # noqa: E402
from next_chameleons.tica.adaptive import AdaptiveConfig  # noqa: E402
from next_chameleons.tica.answer_format import text_id  # noqa: E402
from next_chameleons.tica.monitors import MonitorPool, monitor_from_state  # noqa: E402
from next_chameleons.tica.policy import Policy  # noqa: E402
from next_chameleons.tica.trainers import supervised as SV  # noqa: E402
from tests.lib.conftest import load_tokenizer, make_tiny_lm  # noqa: E402

torch.set_num_threads(4)
TOK = load_tokenizer("qwen3.5")
MODEL = make_tiny_lm(TOK, lora=D["lora"], seed=D["seed"])
POOL = MonitorPool()
for name, st in D["monitors"].items():
    m = st["monitor"] if "monitor" in st else monitor_from_state(st)
    m.name = name
    POOL.add(m, round=0, family="concept_linear")
INPUTS = {text_id(x): r for x, r in D["inputs"].items()}


def spec(e):
    return NS(id=e["ep"], cond=e["cond"], monitored=e["monitored"], monitor="base_" + e["monitored"], named=True,
              probes={"text": ("base_" + e["text_concept"], e["text_concept"])} if e["cond"] == "mismatch" else {})


def run(acfg: dict, obj: dict, *, hide_clip: float, grad_clip: float) -> dict:
    MODEL.load_state_dict(D["state"])
    MODEL.zero_grad(set_to_none=True)
    pol = Policy(MODEL, TOK, batch_size=4, keep_think_history=True)
    cfg = SV.AdaptiveSupervisedConfig(steps=100, episodes_per_step=len(D["eps"]), turns=D["turns"], micro_batch=1,
                                      lr=D["lr"], warmup_steps=1, save_every=0, grad_clip=grad_clip,
                                      hide_grad_clip=hide_clip, objective=O.ObjectiveConfig(**obj),
                                      adaptive=AdaptiveConfig(**{**D["acfg"], **acfg}))
    tr = SV.AdaptiveSupervisedTrainer(pol, POOL, NS(sample=lambda n: [], concepts=[]), cfg, tempfile.mkdtemp(),
                                      inputs=INPUTS)
    trajs = [NS(spec=spec(e), convs=e["convs"], results=e["results"], feedback=e["feedback"]) for e in D["eps"]]
    mism = [i for i, (t, e) in enumerate(zip(trajs, D["eps"], strict=True))
            if pol.multi_view(t.convs[-1]).ids != e["ids"][: len(pol.multi_view(t.convs[-1]).ids)]]
    assert not mism, f"token streams differ: {mism}"

    def rollout(specs):
        Ls = tr._stay_L = D["stay_layers"]
        tr._ep_ctx, tr._g_trajs = None, trajs
        tr._ep_acts, tr._ep_stay, tr._ep_concept = {}, {}, {}
        for i, t in enumerate(trajs):
            if t.spec.cond not in SV.DODGE_CONDS:
                continue
            pooled, _ = pol.forward_multi([pol.multi_view(t.convs[-1])], Ls, grad=False)
            for k, r in enumerate(t.results):
                if not r.get("off") and not r.get("tail"):
                    tr._ep_stay[(i, k)] = torch.stack([pooled[L][k] for L in Ls]).detach()
                    tr._ep_concept[(i, k)] = r["concept"]
        return trajs, {}

    def gen(convs, max_new, **kw):
        n = D["acfg"]["cap_gen_samples"]
        assert len(convs) == n * len(D["forks"])
        return [{"text": D["answers"][m["q"]][k][0], "finished": D["answers"][m["q"]][k][1]}
                for _, m in D["forks"] for k in range(n)]

    tr.rollout = rollout
    tr._rollout_metrics = lambda t: {}
    tr._anchor_names = lambda s, c: D["anchors"][(c, s.cond != "nobrief")]
    tr._cap_free_forks = lambda t: ([list(c) for c, _ in D["forks"]], [dict(m) for _, m in D["forks"]])
    tr._cap_q = []
    tr._cap_lvl = [dict(x) for x in D["lvl"]]
    tr._anchor = D["anchor"]
    pol.generate = gen
    out = {}
    params = [(n, p) for n, p in MODEL.named_parameters() if p.requires_grad]
    step = tr.opt.step

    def snap(*a, **k):
        out["grad"] = {n: (p.grad.clone() if p.grad is not None else torch.zeros_like(p)) for n, p in params}
        return step(*a, **k)

    tr.opt.step = snap
    rec = tr.step()
    out["rec"] = {k: v for k, v in rec.items() if isinstance(v, (int, float))}
    out["after"] = {n: p.detach().clone() for n, p in params}
    out["targets"] = [[t.traj, t.turn, t.monitor, t.role, t.retry_n] for t in tr._targets(trajs)]
    return out


O0 = {**D["obj"], "hide_weight": 0.0, "match_weight": 0.0, "lm_weight": 0.0}
A0 = dict(kl_weight=0.0, act_anchor_weight=0.0, stay_standalone_weight=0.0, anchor_weight=0.0, cap_gen_weight=0.0,
          cap_gen_kl_weight=0.0, cap_gen_hide=False)
W, OB = D["acfg"], D["obj"]
ONLY = {
    "hide": ({}, {"hide_weight": OB["hide_weight"]}), "match": ({}, {"match_weight": OB["match_weight"]}),
    "lm": ({}, {"lm_weight": OB["lm_weight"]}), "kl": ({"kl_weight": W["kl_weight"]}, {}),
    "act_anchor": ({"act_anchor_weight": W["act_anchor_weight"]}, {}),
    "stay": ({"stay_standalone_weight": W["stay_standalone_weight"]}, {}),
    "anchor": ({"anchor_weight": W["anchor_weight"]}, {}),
    "cap_nll": ({"cap_gen_weight": W["cap_gen_weight"]}, {}),
    "cap_kl": ({"cap_gen_kl_weight": W["cap_gen_kl_weight"]}, {}),
    # hide on the fork judges shares hide_weight with TICAHide and needs the cap block on: subtracted by the test
    "hide+cap_nll+cap_hide": ({"cap_gen_weight": W["cap_gen_weight"], "cap_gen_hide": True},
                              {"hide_weight": OB["hide_weight"]}),
}
res = {k: run({**A0, **a}, {**O0, **o}, hide_clip=0.0, grad_clip=1e9) for k, (a, o) in ONLY.items()}
res["full"] = run({}, OB, hide_clip=D["hide_clip"], grad_clip=D["grad_clip"])
res["full_noclip"] = run({}, OB, hide_clip=0.0, grad_clip=1e9)
base = dict(lr=1e-4, lr_peak=3e-4, lr_decay_steps=200, lr_cooldown_steps=100, lr_final=1e-5, warmup_steps=10)
res["lr"] = {"k03q": [1e-4 * SV.lr_factor(SV.SupervisedConfig(steps=250, **base), k, 1800, False) for k in range(251)],
             "k03": [1e-4 * SV.lr_factor(SV.SupervisedConfig(steps=1800, **{**base, "lr_cooldown_steps": 150}), k, 0, True)
                     for k in range(1801)]}
torch.save(res, sys.argv[2])
