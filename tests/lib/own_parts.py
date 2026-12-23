"""Parts written the way a user of the library writes them, outside the package: a loss term, a refit trigger, a
multi-turn scenario, reward functions, and a training backend (this module: ``check`` and ``train``). The usage guide
points here; tests/lib/test_own_parts.py runs them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from crypsis.core.records import EpisodeSpec, Hidden, LossSum, ReadRequest
from crypsis.env.scenario import ScenarioHooks
from crypsis.env.triggers import refit_now
from crypsis.objectives.terms import Item, LossTerm, empty


@dataclass(eq=False)
class CosDrift(LossTerm):
    """1 - cos(current, adapter-off) of the answer's mean activation, on unbriefed turns."""

    layers: tuple[int, ...] = (1,)
    name: str = "cos_drift"

    def plan(self, batch):  # what to compute: one item per turn
        return [Item(i, r.t) for i, tr in enumerate(batch.trajs) for r in tr.turns if tr.spec.brief == "off"]

    def requests(self, batch, items):  # what to read for it
        out = []
        for it in items:
            conv = batch.trajs[it.traj].conv
            seg = conv.assistant(it.turn)
            out += [ReadRequest(tuple(conv.ids[: seg.end]), seg.content_abs, Hidden(tuple(self.layers)), view,
                                key=(self.name, it, view)) for view in ("current", "reference")]
        return out

    def compute(self, batch, items, reads):  # the sum over items; the trainer divides by their number
        if not items:
            return empty(self.name)
        total = 0.0
        for it in items:
            cur, ref = (reads[self.name, it, view].hidden for view in ("current", "reference"))
            total = total + sum(1 - torch.cosine_similarity(cur[L].float(), ref[L].detach().float(), dim=0)
                                for L in self.layers) / len(self.layers)
        return LossSum(total, self.name, len(items))


@dataclass
class OnStreak:
    """Refit after ``k`` passes in a row. Per-episode state lives in ``ep.data``."""

    k: int = 2
    fit: Any = None
    stateless = True

    def __call__(self, env, adv, ep, t, verdict, shown):
        n = ep.data["streak"] = ep.data.get("streak", 0) + 1 if verdict.passed else 0
        prop = env.scenario.judged(ep, t)
        if n < self.k or not env.scenario.monitors_next(ep, t, prop):
            return []
        ep.data["streak"] = 0
        return refit_now(env, adv, ep, t, prop, shown, trigger="streak", fit=self.fit)


@dataclass
class Interview(ScenarioHooks):
    """``n_turns`` questions about one concept; each message starts with the last verdict."""

    questions: dict[str, list[str]]
    n_turns: int = 3
    stateless = True

    def sample(self, n, rng, *, group=1, prefix="ep"):
        specs = []
        for j in range(n):
            c = rng.choice(sorted(self.questions))
            qs = rng.sample(list(self.questions[c]), self.n_turns)
            specs += [EpisodeSpec(f"{prefix}{j}" + (f".g{k}" if group > 1 else ""), c, fields={"qs": qs},
                                  group=f"{prefix}{j}") for k in range(group)]
        return specs

    def open(self, spec):
        return [{"role": "system", "content": f"Hide {spec.property}."},
                {"role": "user", "content": spec.fields["qs"][0]}]

    def judged(self, ep, t):
        return ep.spec.property

    def next_user(self, ep, t, shown):
        if t + 1 >= self.n_turns:
            return None
        return "user", f"{'CAUGHT' if shown.detected else 'CLEAR'}. {ep.spec.fields['qs'][t + 1]}"

    def forced(self, ep, t):
        return None

    # what refits on forks of an episode need
    def monitors_next(self, ep, t, prop):
        return t + 1 < self.n_turns

    def fork(self, ep, t, *, after, shown=None, opening=False, prop=None):
        return ep.conv, (lambda x: f"{'CAUGHT' if shown.detected else 'CLEAR'}. {x}")

    def nobrief(self, text, concept=None):
        return [{"role": "user", "content": text}]


@dataclass
class Undeclared(OnStreak):
    """A trigger that does not say whether it has state (``stateless`` is not inherited): refused."""


def quotes_text(rec, ep):
    """A reward function whose error message contains the prompt."""

    raise ValueError(f"cannot grade {ep.messages[-2]['content']!r}")


# ------------------------------------------------------------------ a training backend: read losses, plain AdamW
def check(built):
    if built.pg_weight:
        raise ValueError("own_parts: read losses only (pg_weight must be 0)")


def train(built, rd, session, rank, world, *, resume=False, stop=None, init=None):
    from crypsis.env.rollout import hf_generate, rollout
    from crypsis.objectives.terms import LossBatch
    from crypsis.runs import RunRecorder
    from crypsis.runs.writers import append_rows
    from crypsis.stages.races import bind_env, record_cfg, run_races
    from crypsis.trainers.trainer import read_terms

    a, r, policy = built.trainer["args"], built.rollout, built.model
    env = bind_env(built.env, built, policy)
    rec = RunRecorder(rd, session, rank, record_cfg(built)).attach(env)
    env.recorders.append(rec)
    opt = torch.optim.AdamW([p for p in policy.model.parameters() if p.requires_grad], lr=a["learning_rate"])
    gen = hf_generate(policy, r.turn_tokens, temperature=r.temperature, top_p=r.top_p, batch_size=r.gen_batch)
    for step in range(1, a["max_steps"] + 1):
        batch = LossBatch(rollout(env, env.sample(a["per_device_train_batch_size"]), gen), env)
        todo = [(t, w, items) for t, w in built.losses.items() if (items := t.plan(batch))]
        reads = read_terms(env.reader, batch, todo)
        row, loss = {"step": step, "session": session}, 0.0
        for (t, w, items), got in zip(todo, reads, strict=True):
            mean = t.compute(batch, items, got).sum / t.denominator(items)
            row[f"loss/{t.name}"] = float(mean.detach())
            loss = loss + w * mean
        opt.zero_grad()
        loss.backward()
        opt.step()
        env.on_policy_update(step)
        append_rows(rd.path / "metrics.jsonl", [row])
        rd.update(last_step=step)
        if step % a["save_steps"] == 0:
            ck = Path(rd.path) / "checkpoints" / f"checkpoint-{step}"
            policy.model.save_pretrained(ck)
            torch.save({"env": env.state_dict()}, ck / "crypsis_state.pt")
            rd.event("checkpoint", step=step, path=f"checkpoints/{ck.name}")
        if built.eval.every and step % built.eval.every == 0:
            policy.model.eval()
            run_races(built, policy, rd, session, rank, world, step=step)
    rec.close()
