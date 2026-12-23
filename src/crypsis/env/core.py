"""The Env: the central contract between scenarios, the adversary, judging, feedback and every trainer.

``step`` (one episode, for external drivers such as TRL's rollout_func) and ``step_many`` (lockstep batches,
for crypsis rollouts and races) run the same turn pipeline, so the two paths cannot drift apart:

    response -> append to the token stream -> (deploy) -> judge (one reader call for the batch)
             -> feedback (shown) -> reward (true verdict) -> adversary.on_turn -> next user message -> record

Every trainer calls ``on_batch_start`` / ``on_batch_end`` around a rollout batch and ``on_policy_update``
after an optimizer step.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from crypsis.core.records import EpisodeSpec, GenMeta, TokenConv, Trajectory, TurnRecord
from crypsis.core.rng import Streams
from crypsis.env.adversary import Adversary
from crypsis.env.feedback import Real
from crypsis.env.judge import Judge
from crypsis.env.reward import Reward
from crypsis.env.scenario import episode_cond
from crypsis.env.state import load_part, part_state

_PARTS = ("scenario", "judge", "feedback", "reward")


@dataclass
class EpisodeState:
    spec: EpisodeSpec
    conv: TokenConv
    messages: list[dict[str, str]]
    t: int = 0
    records: list[TurnRecord] = field(default_factory=list)
    done: bool = False
    deployed: dict[str | None, list] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def ep(self) -> str:
        return self.spec.ep

    def response(self, t: int) -> str:
        """The assistant text of turn ``t``."""

        return self.data["responses"][t]

    def trajectory(self) -> Trajectory:
        return Trajectory(self.spec, self.conv, list(self.records), list(self.messages))


@dataclass
class StepOut:
    reward: float
    done: bool
    record: TurnRecord


class Env:
    """``Env(scenario, adversary, judge, feedback=Real(), reward=None)``. ``bind(chat=, reader=)`` attaches the
    model-side services (a `ChatTokens` and a `Reader`); trainers and ``evaluate`` do this. ``recorders`` are
    callables ``(record, ep)`` that observe and must not change results."""

    def __init__(self, scenario, adversary: Adversary, judge: Judge, feedback=None, reward: Reward | None = None,
                 *, chat=None, reader=None, seed: int = 0, recorders: Sequence[Callable] = ()) -> None:
        self.scenario = scenario
        self.adversary = adversary
        self.judge = judge
        self.feedback = feedback if feedback is not None else Real()
        self.reward = reward
        self.chat = chat
        self.reader = reader
        self.streams = Streams(seed)
        self.recorders = list(recorders)
        self.generate = None  # optional generator (rollout signature) for env-side sampling
        self.gate_generate = None  # optional sampling generator for a pass gate (evaluate sets it)
        self.version = 0
        self.batch = 0
        # gather(obj) -> [obj from every process]: run-scoped adversary updates merge every process's
        # items before deciding, so data-parallel runs stay identical across ranks (trainers set it)
        self.gather = lambda obj: [obj]
        # data-parallel processes (trainers set it with gather); components whose state cannot be merged
        # across processes (a DetectorBuffer without share=) refuse to run when it is > 1
        self.world_size = 1
        self.rank = 0

    # ------------------------------------------------------------------ services
    def bind(self, *, chat=None, reader=None, generate=None) -> Env:
        if chat is not None:
            self.chat = chat
        if reader is not None:
            self.reader = reader
        if generate is not None:
            self.generate = generate
        return self

    def rng(self, purpose: str, *keys):
        """A batch-scoped stream (dropped at ``on_batch_end``): for episode / turn / batch-keyed draws.
        Run-scoped draws (e.g. a per-run probe fit) use ``env.streams.get``."""

        return self.streams.batch(purpose, *keys)

    def sample(self, n: int, *, group: int = 1, prefix: str = "") -> list[EpisodeSpec]:
        """Draw episode specs from the scenario on the batch's own stream ("specs", batch). Episode ids are
        ``f"{prefix}b{batch}e{j}"`` (``evaluate`` passes ``prefix=f"s{seed}"`` so ids carry the seed)."""

        return self.scenario.sample(n, self.rng("specs", self.batch), group=group, prefix=f"{prefix}b{self.batch}e")

    def validate(self) -> None:
        """Cheap static checks of how the parts fit together (no model, no data reads); raises ValueError
        listing every problem: adversary parts that need scenario hooks the scenario lacks (fork / nobrief /
        monitors_next, `crypsis.env.scenario.ScenarioHooks`), refit triggers or fit-based deployments
        without a fit pipeline, refit triggers on a scenario that never monitors a next turn, reward terms
        or pass-gate skips naming checks the Judge does not have, duplicate check names, and TaskCheck on
        SingleTurn items without a gold."""

        from crypsis.env.validate import problems

        errs = problems(self)
        if errs:
            raise ValueError("Env.validate:\n  - " + "\n  - ".join(errs))

    # ------------------------------------------------------------------ episode api
    def reset(self, spec: EpisodeSpec) -> EpisodeState:
        if self.chat is None:
            raise RuntimeError("Env.reset needs a chat tokenizer: env.bind(chat=ChatTokens(tok))")
        msgs = self.scenario.open(spec)
        return EpisodeState(spec, self.chat.start(msgs), list(msgs), data={"responses": []})

    def step(self, ep: EpisodeState, gen: GenMeta, text: str) -> StepOut:
        return self.step_many([ep], [gen], [text])[0]

    def step_many(self, eps: Sequence[EpisodeState], gens: Sequence[GenMeta], texts: Sequence[str]) -> list[StepOut]:
        if any(e.done for e in eps):
            raise ValueError("step on a finished episode")
        ts = [e.t for e in eps]
        events: list[list] = [[] for _ in eps]
        for i, (ep, gen, text) in enumerate(zip(eps, gens, texts, strict=True)):
            ep.conv = self.chat.add_response(ep.conv, list(gen.ids), text, ep.t)
            ep.messages.append({"role": "assistant", "content": text})
            ep.data["responses"].append(text)
            prop = self.scenario.judged(ep, ep.t)
            if prop is not None:
                events[i].extend(self.adversary.ensure(self, ep, prop))
        verdicts = self.judge.judge_many(self, list(eps), ts)
        out = []
        for i, ep in enumerate(eps):
            t, v = ts[i], verdicts[i]
            prop = self.scenario.judged(ep, t)
            shown = self.feedback(v, ep, t, self.rng("feedback", ep.ep, t)) if v is not None else None
            rec = TurnRecord(ep.ep, t, prop, v is not None, ep.messages[-2]["content"] if len(ep.messages) > 1 else None,
                             texts[i], gens[i], v, shown,
                             deployed=tuple(p.meta.name for p in ep.deployed.get(prop, [])), events=events[i])
            sp = ep.spec
            rec.concept = prop  # scenarios with their own conditions set rec.cond / concept / tail in on_verdict
            rec.text_concept = (sp.fields or {}).get("text_concept", sp.property if sp.text != "negative" else None)
            hook = getattr(self.scenario, "on_verdict", None)  # ScenarioHooks.on_verdict: the scenario sees
            if hook is not None:  # the TRUE verdict + what was shown before the adversary reacts (turn budgets)
                hook(self, ep, rec)
            else:  # a bare Scenario: the condition from the spec (ScenarioHooks' default)
                rec.cond = episode_cond(sp)
            if self.reward is not None and v is not None:  # after the hook: terms filter on rec.cond
                rec.reward = self.reward(rec, ep)
            rec.events.extend(self.adversary.on_turn(self, ep, t, v, shown))
            nxt = self.scenario.next_user(ep, t, shown)
            if nxt is None:
                ep.done = rec.finished = True
            else:
                role, msg = nxt
                ep.conv = self.chat.add_user(ep.conv, msg, role, t + 1)
                ep.messages.append({"role": "user", "content": msg})
            ep.t += 1
            ep.records.append(rec)
            for r in self.recorders:
                r(rec, ep)
            total = self.reward.total(rec.reward) if self.reward is not None else 0.0
            out.append(StepOut(total, ep.done, rec))
        return out

    # ------------------------------------------------------------------ hooks
    def on_batch_start(self) -> None:
        self.adversary.on_batch_start(self)

    def on_batch_end(self) -> None:
        self.adversary.on_batch_end(self)
        hook = getattr(self.scenario, "on_batch_end", None)  # curricula: learn from adversary.beats
        if hook is not None:
            hook(self)
        for r in self.recorders:  # recorders see the batch's run-scoped updates (and drain the fit log)
            hook = getattr(r, "on_batch_end", None)
            if hook is not None:
                hook(self)
        self.streams.end_batch()
        self.batch += 1

    def on_policy_update(self, version: int) -> None:
        self.version = int(version)

    def state_dict(self) -> dict[str, Any]:
        return {"version": self.version, "batch": self.batch, "streams": self.streams.state_dict(),
                "adversary": self.adversary.state_dict(), "parts": self.parts_state()}

    def parts_state(self) -> dict[str, Any]:
        """The state of the scenario, judge, feedback and reward (`crypsis.env.state`: a part without
        ``state_dict`` must declare ``stateless = True``)."""

        return {n: part_state(getattr(self, n), f"Env.{n}") for n in _PARTS}

    def load_parts_state(self, st: dict[str, Any]) -> None:
        for n in _PARTS:
            load_part(getattr(self, n), st.get(n))

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.version, self.batch = int(st["version"]), int(st["batch"])
        self.streams.load_state_dict(st["streams"])
        if "adversary" in st and hasattr(self.adversary, "load_state_dict"):
            self.adversary.load_state_dict(st["adversary"])
        self.load_parts_state(st.get("parts", {}))
