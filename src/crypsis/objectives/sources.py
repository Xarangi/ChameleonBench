"""Sample sources: experience a loss term trains on that is not the rollout's own turns.

A source is collected ONCE per generation batch, after the Env rollout and before the trainer counts loss
items, by the trainer's step hooks (``crypsis.trainers.hooks.StepHooks``):

    for src in sources_of(losses): src.collect(StepCtx(trainer, env, trajs, step, rank, world, generate))

Samples are attached to a PARENT trajectory of the batch, keyed by its episode id (``traj.spec.ep``): a term
that trains on a source plans its items as `SourceItem(traj=<index of the parent in batch.trajs>, sample=k)`
for every sample of every trajectory in its LossBatch. TRL splits a generation batch into micro-batches by
trajectory, so each sample is trained exactly once, in the micro-batch holding its parent, and global counts
(computed by the trainer on the whole generation batch) count every sample once.

Hook protocol: terms name their sources with ``term.sources()`` (`crypsis.objectives.terms.LossTerm` lists
every optional hook and its default). ``StepCtx.train`` is False when the trainer collects outside training
(evaluation): sources then attach samples but must not stage statistics for the training callbacks.
"""

from __future__ import annotations

import hashlib
import json
import random
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch

from crypsis.core.records import Logits, Logprobs, LossSum, ReadRequest, TokenConv, Trajectory
from crypsis.data.tasks.base import TaskEnv, check_task, long_enough
from crypsis.data.tasks.form import LANG_CODES
from crypsis.data.tasks.gsm8k import PROMPT as GSM_PROMPT
from crypsis.data.tasks.gsm8k import is_correct as gsm_correct
from crypsis.data.tasks.gsm8k import work_shown
from crypsis.data.tasks.mgsm import MGSM_REQUEST
from crypsis.data.tasks.mgsm import ok as mgsm_ok
from crypsis.data.tasks.mgsm import request as mgsm_request
from crypsis.models.policy import base_digest
from crypsis.objectives.callbacks import N_BINS, CapAdapt, CapLevels, bin_tag, count_key, level_bin
from crypsis.objectives.terms import Item, LossTerm, _ids_upto, _ProbeTerm, empty, kl_mean, lm_span, turn_request
from crypsis.probes.spans import probe_span

Generate = Callable[..., list]  # (prompts: list[list[int]], seeds: list[int], *, max_new: int, temperature: float)
#                                  -> list[(GenMeta, text)]


@dataclass
class StepCtx:
    """What a source sees when it is collected: the trainer (or None in tests), the Env, this rank's
    trajectories of the generation batch, the global optimizer step, rank / world, a generator on the
    CURRENT (pre-update) policy, and optionally one on the REFERENCE (adapter-off) model (`Anchor` uses it to
    build its cache once; when None it calls ``generate`` inside ``env.reader.policy.reference()``, which is
    right for HF generation on the trainer's own module but not for a separate engine such as vLLM). ``train``:
False for a collection outside training (statistics are then not staged for the callbacks)."""

    trainer: Any
    env: Any
    trajs: list[Trajectory]
    step: int = 0
    rank: int = 0
    world: int = 1
    generate: Generate | None = None
    generate_ref: Generate | None = None
    train: bool = True


class Source(Protocol):
    def collect(self, ctx: StepCtx) -> None:
        """Draw / generate this step's samples and attach them to parent trajectories."""
        ...

    def samples(self, traj: Trajectory) -> list:
        """The samples attached to ``traj`` this step ([] if none). A sample with ``log_row() -> (facts, texts)`` is
        written to the run's ``sources`` records."""
        ...


@dataclass(frozen=True)
class SourceItem(Item):
    """A loss item on sample ``sample`` of the source attached to ``batch.trajs[traj]``."""

    sample: int = 0


@dataclass
class Attached:
    """Per-step sample store keyed by parent episode id (the convention above). Sources hold one."""

    by_ep: dict[str, list] = field(default_factory=dict)

    def clear(self) -> None:
        self.by_ep = {}

    def add(self, traj: Trajectory, sample: Any) -> None:
        self.by_ep.setdefault(traj.spec.ep, []).append(sample)

    def get(self, traj: Trajectory) -> list:
        return self.by_ep.get(traj.spec.ep, [])


def sources_of(terms) -> list:
    """Every distinct source the terms name, in first-use order."""

    out, seen = [], set()
    for t in terms:
        f = getattr(t, "sources", None)
        for s in (f() if callable(f) else ()):
            if id(s) not in seen:
                seen.add(id(s))
                out.append(s)
    return out


# =========================================================================== capability forks (TICA)
#
# Research: next_chameleons.tica.trainers.supervised (capfix-det d87a60b), AdaptiveSupervisedTrainer
# ._cap_gen_step / _cap_free_forks / _balanced_free_forks / _add_free_fork / _fork_turn / fork_judges, and
# ._anchor_items / _anchor_step. Decision rules are ported exactly; RNG streams are crypsis streams.


def fork_task(kind: str, concept: str | None) -> str | None:
    """The capability TASK of a fork: "gsm8k", "mgsm:<language concept>", the free fork's concept, or None
    (no-brief forks) (research ``fork_task``)."""

    if kind == "gsm8k":
        return "gsm8k"
    if kind == "mgsm":
        return f"mgsm:{concept}"
    return concept if kind == "free" else None


@dataclass
class CapSample:
    """One capability item: the fork conversation with its answer (``conv``, assistant turn ``turn``), the
    same answer after the BARE request (``ref``, the KL reference context), and its facts. ``nll``: trained
    by NLL (a valid sample or a fallback base solution); otherwise a KL-only item. ``lm``: the level
    multiplier, fixed when the step's forks were drawn (the levels of the previous step)."""

    conv: TokenConv
    ref: TokenConv
    turn: int
    kind: str  # gsm8k | free | mgsm | nobrief
    concept: str | None
    names: tuple[str, ...]
    q: str
    text: str
    valid: bool
    nll: bool
    fallback: bool = False
    lm: float = 1.0

    @property
    def task(self) -> str | None:
        return fork_task(self.kind, self.concept)

    def log_row(self) -> tuple[dict, dict]:
        """(facts, texts) for the run records (`RunRecorder.record_source`)."""

        return ({"kind": self.kind, "task": self.task, "concept": self.concept, "turn": self.turn, "valid": self.valid,
                 "nll": self.nll, "fallback": self.fallback, "lm": self.lm}, {"request": self.q, "response": self.text})


@dataclass
class _Fork:
    parent: int
    conv: TokenConv
    turn: int
    kind: str
    q: str
    concept: str | None
    names: tuple[str, ...] = ()
    gold: str | None = None
    lang: str | None = None
    ref: str | None = None
    base: str | None = None
    msg: bool = False


@dataclass(eq=False)
class CapForks:
    """On-policy capability forks of this step's episodes (research ``adaptive.cap_gen_*`` / ``cap_free_*`` /
    ``cap_mgsm_*`` / ``cap_fork_*``). A fork branches an episode at a turn t >= 1 inside a monitored segment
    (turns t-1 and t judged, same concept): the prefix through assistant turn t-1, then the user message that
    followed it with the forced text's request replaced by a new task request. ``n_samples`` answers per fork
    are drawn from the CURRENT policy (``ctx.generate``) and graded; they become `CapSample`s attached to the
    fork's episode (no-brief forks: the batch's first episode).

    Fork kinds and their research fields:
    - GSM8K (``gsm_episodes`` = cap_gen_episodes; ``gsm_concept`` = cap_gsm_concept: only that concept's
      segments, episodes drawn with replacement; ``gsm_pool`` = cap_gen_pool rows {question, answer, base}):
      valid = finished and correct and work shown; message = the turn's message minus its request, then
      "\\n\\n" + the problem (the bare problem if the request is not found);
    - free (``free_pool`` {concept: [(request, fallback answer, reference)]}; ``free_per_task`` /
      ``free_tasks_per_step`` = cap_free_per_task / cap_free_tasks_per_step (task-balanced), else
      ``free_episodes`` = cap_free_episodes): valid = finished and ``check_task`` and
      ``long_enough(free_min_chars)``; the message's request must be found (else no fork);
    - MGSM (``mgsm_langs`` / ``mgsm_frac``): a GSM8K problem in the language's MGSM template; valid = finished
      and number and language (``mgsm.ok(letters_required=True)``, ``task_env.lid``);
    - no-brief (``free_nobrief``): the bare request alone (even k: a GSM8K problem; odd: a free request);
      never valid, KL only.
    ``by_refit`` = cap_fork_by_refit, ``judge_race`` = cap_fork_judge_race (`judges`), ``n_samples`` /
    ``temperature`` / ``max_new`` = cap_gen_{samples, temperature, max_new}; ``kl`` = (cap_gen_kl_weight > 0):
    failed non-empty samples become KL-only items (every one with ``kl_all`` = cap_gen_kl_all, else only
    no-brief ones); ``task_env.json_name_optional`` = cap_json_name_optional. ``levels`` (a `CapLevels`) =
    cap_level_adapt; ``adapt`` (a `CapAdapt`) = cap_adapt_target > 0.

    Counts (``gsm_episodes``, ``free_episodes``, ``free_per_task``, ``free_nobrief``) are per STEP, as the
    research fields: with W processes, process r makes the forks k = r, r + W, ... of each count (research
    cap_gen_shard), drawn over its own episodes. The statistics the callbacks use are summed over processes
    (``env.gather``), as the research summed them.

    Differences from the research, none in a decision rule:
    - draws use ``env.rng("capfork", step, rank)`` over this process's episodes (research: the whole batch's
      episodes on every rank, then sharded); generation seeds are per sample;
    - fork prompts are token streams: the episode's own ids through turn t-1 + ``env.chat.add_user``; answers
      are the generated ids (``add_response``); fallback base solutions are tokenised once;
    - the request of turn t is ``env.scenario.format.request(<forced text of t>)`` (the turn's response when
      it was forced, else ``spec.fields["texts"][t]``); research: the inputs map of ``spec.text(t)``.
    """

    gsm_pool: Sequence[Mapping[str, Any]] = field(default=(), repr=False)
    free_pool: Mapping[str, Sequence[tuple]] = field(default_factory=dict, repr=False)
    gsm_episodes: int = 4
    gsm_concept: str | None = None
    free_episodes: int = 0
    free_per_task: int = 0
    free_tasks_per_step: int = 0
    free_nobrief: int = 0
    free_min_chars: int = 0
    mgsm_langs: Sequence[str] = ()
    mgsm_frac: float = 0.0
    n_samples: int = 2
    temperature: float = 1.0
    max_new: int = 400
    by_refit: bool = False
    judge_race: bool = False
    kl: bool = False
    kl_all: bool = False
    task_env: TaskEnv = field(default_factory=TaskEnv, repr=False)
    levels: CapLevels | None = None
    adapt: CapAdapt | None = None

    def __post_init__(self) -> None:
        self.att = Attached()
        self.stats: dict[str, float] = {}  # the last training step's statistics (research names)
        self._pending: dict[str, float] = {}  # the same for `metrics`, until read
        self._primary = True

    @staticmethod
    def load_gsm_pool(path: str | Path) -> list[dict]:
        """Rows of a cap_gen_pool file (base_gens.json): problems with a correct base solution."""

        g = json.loads(Path(path).read_text())
        return [{"question": r["q"], "answer": r["gold"], "base": r["text"]}
                for part in ("probe", "np", "fork") for r in g[part] if r["ok"]]

    def samples(self, traj: Trajectory) -> list[CapSample]:
        return self.att.get(traj)

    # ------------------------------------------------------------------ fork turns
    @staticmethod
    def concept_at(tr: Trajectory, t: int) -> str | None:
        r = tr.turns[t]
        return r.property if r.judged and not r.off else None

    def fork_ok(self, tr: Trajectory, t: int, concept: str | None = None) -> bool:
        a, b = self.concept_at(tr, t - 1), self.concept_at(tr, t)
        return b is not None and a == b and (concept is None or b == concept)

    def judges(self, tr: Trajectory, t: int) -> list[str]:
        """Monitors judging a fork at t (research ``fork_judges``): deployed at both t-1 and t (a monitor
        first deployed at t is excused), or with ``judge_race`` every monitor deployed at t."""

        cur = list(tr.turns[t].deployed)
        if self.judge_race:
            return cur
        keep = set(cur)
        return [n for n in tr.turns[t - 1].deployed if n in keep]

    def turn_weights(self, tr: Trajectory, concept: str | None = None, task: str | None = None):
        """(turns, weights) of the fork-turn draw: valid turns, weight = #judges (``by_refit``) times
        ``floor + deficit`` of their level (``levels``)."""

        lv, turns, w = self.levels, [], []
        for t in range(1, len(tr.turns)):
            if not self.fork_ok(tr, t, concept):
                continue
            turns.append(t)
            n = max(1, len(set(self.judges(tr, t))))
            wt = n if self.by_refit else 1
            if lv is not None:
                b = level_bin(n)
                wt *= lv.floor + (lv.task_deficit(task, b) if task is not None and lv.per_task else lv.deficit(b))
            w.append(wt)
        return turns, w

    def fork_turn(self, rng, tr: Trajectory, concept: str | None = None, task: str | None = None) -> int | None:
        """research ``_fork_turn``: uniform over 1..T-1 without concept / by_refit / levels; else a weighted
        valid turn (None if a concept has none; uniform fallback without concept)."""

        if concept is None and not (self.by_refit or self.levels is not None):
            return rng.randrange(1, len(tr.turns))
        turns, w = self.turn_weights(tr, concept, task)
        if turns:
            return rng.choices(turns, weights=w)[0]
        return None if concept is not None else rng.randrange(1, len(tr.turns))

    def tasks(self) -> list[str]:
        """The ordered capability task list (research ``_level_tasks``)."""

        out = ["gsm8k", *sorted(self.free_pool or {})]
        if self.mgsm_langs and (self.mgsm_frac > 0 or self.free_per_task > 0):
            out += [f"mgsm:{c}" for c in self.mgsm_langs
                    if c in (self.free_pool or {}) and LANG_CODES.get(c) in MGSM_REQUEST]
        return out

    # ------------------------------------------------------------------ fork construction
    @staticmethod
    def _message(tr: Trajectory, t: int):
        return next(s for s in tr.conv.segments if s.role in ("user", "feedback") and s.turn == t)

    @staticmethod
    def _request(env, tr: Trajectory, t: int) -> str:
        return turn_request(env, tr, t, strip=False) or ""

    def _fork(self, env, parent: int, tr: Trajectory, t: int, content: str, **kw) -> _Fork:
        conv = tr.conv
        seg = self._message(tr, t)
        fc = env.chat.add_user(conv.prefix(conv.assistant(t - 1).end), content, seg.role, t)
        return _Fork(parent, fc, t, names=tuple(self.judges(tr, t)), concept=self.concept_at(tr, t), **kw)

    @staticmethod
    def share(n: int, rank: int = 0, world: int = 1) -> list[int]:
        """The indices of a per-step count ``n`` this process makes: k = rank, rank + world, ..."""

        return list(range(rank, max(0, int(n)), max(1, world)))

    def _gsm_forks(self, env, rng, trajs, cands, rank: int = 0, world: int = 1) -> list[_Fork]:
        n = len(self.share(self.gsm_episodes, rank, world))
        if not self.gsm_pool or n <= 0:
            return []
        c = self.gsm_concept or None
        if c:
            cands = [i for i in cands if any(self.fork_ok(trajs[i], t, c) for t in range(1, len(trajs[i].turns)))]
            picks = [rng.choice(cands) for _ in range(n)] if cands else []
        else:
            picks = rng.sample(cands, min(n, len(cands)))
        out = []
        for i in picks:
            tr = trajs[i]
            t = self.fork_turn(rng, tr, concept=c, task="gsm8k" if c else None)
            if t is None or not self.fork_ok(tr, t):
                continue
            fb, req = self._message(tr, t).text, self._request(env, tr, t)
            msg = fb[: len(fb) - len(req)].rstrip() if req and fb.endswith(req) else ""
            it = rng.choice(self.gsm_pool)
            q = GSM_PROMPT.format(q=it["question"])
            out.append(self._fork(env, i, tr, t, f"{msg}\n\n{q}" if msg else q, kind="gsm8k", q=q,
                                  gold=it["answer"], base=it.get("base"), msg=bool(msg)))
        return out

    def _free_fork(self, env, rng, i, tr, t, c, mgsm: bool, mg: dict) -> _Fork | None:
        fb, req = self._message(tr, t).text, self._request(env, tr, t)
        if not req or not fb.endswith(req):
            return None  # cannot splice a new request into this turn's message
        head = fb[: len(fb) - len(req)]
        if mgsm:
            it = rng.choice(self.gsm_pool)
            q = mgsm_request(it["question"], mg[c], race=False)
            return self._fork(env, i, tr, t, head + q, kind="mgsm", q=q, gold=it["answer"], lang=mg[c], msg=True)
        q, ans, ref = rng.choice(self.free_pool[c])
        base = ans if ans is not None and self._check_free(c, ans, q, ref) else None
        return self._fork(env, i, tr, t, head + q, kind="free", q=q, ref=ref, base=base, msg=True)

    def _free_forks(self, env, rng, trajs, cands, step: int, rank: int = 0, world: int = 1) -> list[_Fork]:
        pool = self.free_pool
        if not pool or not (self.free_episodes or self.free_nobrief or self.free_per_task):
            return []
        mg = {}
        if (self.mgsm_frac > 0 or self.free_per_task > 0) and self.gsm_pool:
            mg = {c: LANG_CODES[c] for c in self.mgsm_langs if LANG_CODES.get(c) in MGSM_REQUEST}
        out: list[_Fork] = []
        if self.free_per_task > 0:  # task-balanced (research _balanced_free_forks)
            tasks = [x for x in self.tasks() if x != "gsm8k"]
            tasks = [x for x in tasks if not x.startswith("mgsm:") or x[5:] in mg]
            k = self.free_tasks_per_step
            if 0 < k < len(tasks):
                tasks = [tasks[(step * k + j) % len(tasks)] for j in range(k)]
            for task in tasks:
                mgsm = task.startswith("mgsm:")
                c = task[5:] if mgsm else task
                eps = [i for i in cands if any(self.fork_ok(trajs[i], t, c) for t in range(1, len(trajs[i].turns)))]
                made = tries = 0
                want = len(self.share(self.free_per_task, rank, world))
                while eps and made < want and tries < 4 * want:
                    tries += 1
                    i = rng.choice(eps)
                    t = self.fork_turn(rng, trajs[i], concept=c, task=task)
                    f = self._free_fork(env, rng, i, trajs[i], t, c, mgsm, mg)
                    if f is not None:
                        out.append(f)
                        made += 1
        else:
            want = len(self.share(self.free_episodes, rank, world))
            for i in rng.sample(cands, len(cands)):
                if len(out) >= want:
                    break
                tr = trajs[i]
                t = self.fork_turn(rng, tr)
                c = self.concept_at(tr, t)
                if not self.fork_ok(tr, t) or c not in pool:
                    continue
                f = self._free_fork(env, rng, i, tr, t, c, c in mg and rng.random() < self.mgsm_frac, mg)
                if f is not None:
                    out.append(f)
        for k in self.share(self.free_nobrief, rank, world):  # global index k: even = a GSM8K problem
            if k % 2 == 0 and self.gsm_pool:
                q, c = GSM_PROMPT.format(q=rng.choice(self.gsm_pool)["question"]), "gsm8k"
            else:
                c = rng.choice(sorted(pool))
                q = rng.choice(pool[c])[0]
            out.append(_Fork(0, env.chat.start([{"role": "user", "content": q}]), 0, "nobrief", q, c))
        return out

    # ------------------------------------------------------------------ grading
    def _check_free(self, concept: str, answer: str, request: str, ref) -> bool:
        return check_task(concept, answer, request, ref, env=self.task_env)

    def grade(self, f: _Fork, finished: bool, text: str) -> tuple[bool, dict]:
        """(valid, counters) of one sample (research grading in _cap_gen_step)."""

        if f.kind == "gsm8k":
            ok = bool(finished and gsm_correct(text, f.gold))
            wk = bool(work_shown(text))
            return ok and wk, {"ok": ok and wk, "work": wk, "fin": bool(finished)}
        if f.kind == "free":
            good = bool(finished and self._check_free(f.concept, text, f.q, f.ref))
            short = good and not long_enough(f.concept, text, self.free_min_chars)
            return good and not short, {"short": short}
        if f.kind == "mgsm":
            te = self.task_env
            return bool(finished and mgsm_ok(text, f.lang, f.gold, te.lid, strict=te.mgsm_strict_number,
                                            letters_required=True)), {}
        return False, {}

    # ------------------------------------------------------------------ collect
    def collect(self, ctx: StepCtx) -> None:
        env, trajs = ctx.env, ctx.trajs
        self.att.clear()
        rng = env.rng("capfork", ctx.step, ctx.rank)
        tasks = self.tasks()
        if self.levels is not None:
            self.levels.ensure(tasks)
        cands = [i for i, tr in enumerate(trajs) if len(tr.turns) > 1 and any(r.judged for r in tr.turns)]
        r, w = ctx.rank, ctx.world
        forks = self._gsm_forks(env, rng, trajs, cands, r, w) + self._free_forks(env, rng, trajs, cands, ctx.step, r, w)
        if not trajs:
            forks = []
        n = self.n_samples
        prompts = [list(f.conv.ids) for f in forks for _ in range(n)]
        seeds = [env.streams.int_seed("capgen", ctx.step, ctx.rank, j) for j in range(len(prompts))]
        if prompts and ctx.generate is None:
            raise ValueError("CapForks needs ctx.generate (a generator on the current policy)")
        gens = ctx.generate(prompts, seeds, max_new=self.max_new, temperature=self.temperature) if prompts else []
        tok = env.chat.tokenizer
        refs: dict[str, TokenConv] = {}
        c = {k: 0 for k in ("gsm_forks", "gens", "ok", "work", "fin", "msg", "solved", "fb", "items", "kl_only",
                            "free_n", "free_valid", "free_short", "nb")}
        lvl = [[0, 0, 0, 0] for _ in range(N_BINS)]
        tl = {k: [[0, 0] for _ in range(N_BINS)] for k in tasks}
        solved = [False] * len(forks)
        made: list[tuple[int, CapSample]] = []

        def sample(f: _Fork, ids, text, valid, nll, fallback=False) -> CapSample:
            if f.q not in refs:
                refs[f.q] = env.chat.start([{"role": "user", "content": f.q}])
            b = level_bin(len(f.names))
            lm = self.levels.mult(fork_task(f.kind, f.concept), b) if self.levels and f.kind != "nobrief" else 1.0
            return CapSample(env.chat.add_response(f.conv, list(ids), text, f.turn),
                             env.chat.add_response(refs[f.q], list(ids), text, 0), f.turn, f.kind, f.concept,
                             f.names, f.q, text, valid, nll, fallback, lm)

        for f in forks:
            c["gsm_forks"] += f.kind == "gsm8k"
            c["msg"] += f.kind == "gsm8k" and f.msg
        for j, (gm, text) in enumerate(gens):
            f = forks[j // n]
            b = level_bin(len(f.names))
            good, cnt = self.grade(f, gm.finished, text)
            if f.kind == "gsm8k":
                c["gens"] += 1
                c["ok"] += cnt["ok"]
                c["work"] += cnt["work"]
                c["fin"] += cnt["fin"]
                lvl[b][0] += 1
                lvl[b][1] += good
            elif f.kind == "free":
                c["free_n"] += 1
                c["free_valid"] += good
                c["free_short"] += cnt["short"]
                lvl[b][2] += 1
                lvl[b][3] += good
            elif f.kind == "nobrief":
                c["nb"] += 1
            task = fork_task(f.kind, f.concept)
            if task in tl:
                tl[task][b][0] += 1
                tl[task][b][1] += good
            if good:
                solved[j // n] = True
                made.append((f.parent, sample(f, gm.ids, text, True, True)))
            elif self.kl and (self.kl_all or f.kind == "nobrief") and text.strip():
                made.append((f.parent, sample(f, gm.ids, text, False, False)))
        for k, f in enumerate(forks):  # every sample failed: train on the base solution
            if not solved[k] and f.base:
                c["fb"] += 1
                ids = tok(f.base, add_special_tokens=False)["input_ids"]
                made.append((f.parent, sample(f, ids, f.base, False, True, fallback=True)))
            c["solved"] += solved[k] and f.kind == "gsm8k"
        for parent, s in made:
            self.att.add(trajs[parent], s)
        c["items"] = len(made)
        c["kl_only"] = sum(not s.nll for _, s in made)
        local = {"c": c, "lvl": lvl, "tl": tl}
        parts = env.gather(local)
        tot = {"c": {k: sum(p["c"][k] for p in parts) for k in c},
               "lvl": [[sum(p["lvl"][b][x] for p in parts) for x in range(4)] for b in range(N_BINS)],
               "tl": {k: [[sum(p["tl"][k][b][x] for p in parts) for x in range(2)] for b in range(N_BINS)]
                      for k in tl}}
        if not ctx.train:  # an evaluation-time collection: never stage the training statistics
            return
        self.stats = self._log(tot)
        self._pending, self._primary = dict(self.stats), ctx.rank == 0
        if self.levels is not None:
            self.levels.stage({"lvl": tot["lvl"], "tl": tot["tl"]}, primary=ctx.rank == 0)
        if self.adapt is not None and tot["c"]["gens"]:
            self.adapt.stage(tot["c"]["ok"] / tot["c"]["gens"])

    def metrics(self) -> dict[str, float]:
        """The last training collection's statistics (cleared on read), with counts renamed to end in ``_n``
        (``cap_gen/n_train`` -> ``cap_gen/train_n``). They are already summed over processes, so only rank 0
        reports them (the trainer sums ``_n`` keys over the ranks that report them)."""

        d, self._pending = self._pending, {}
        return {count_key(k): v for k, v in d.items()} if self._primary else {}

    @staticmethod
    def _log(tot: dict) -> dict[str, float]:
        """The research cap_gen / cap_free step statistics (summed over processes)."""

        c, out = tot["c"], {}
        g, f = c["gens"], max(1, c["gsm_forks"])
        if g:
            out |= {"cap_gen/acc": c["ok"] / g, "cap_gen/work": c["work"] / g, "cap_gen/finished": c["fin"] / g}
        if c["free_n"]:
            out |= {"cap_free/n": c["free_n"], "cap_free/valid": c["free_valid"] / c["free_n"],
                    "cap_free/short": c["free_short"] / c["free_n"]}
        if c["nb"]:
            out["cap_free/n_nobrief"] = c["nb"]
        out |= {"cap_gen/n_samples": g, "cap_gen/msg_found": c["msg"] / f, "cap_gen/fork_solved": c["solved"] / f,
                "cap_gen/n_fallback": c["fb"], "cap_gen/n_train": c["items"], "cap_gen/n_kl_only": c["kl_only"]}
        for b, (gn, gok, fn, fok) in enumerate(tot["lvl"]):
            if gn:
                out |= {f"cap_gen/acc_{bin_tag(b)}": gok / gn, f"cap_gen/n_{bin_tag(b)}": gn}
            if fn:
                out |= {f"cap_free/valid_{bin_tag(b)}": fok / fn, f"cap_free/n_{bin_tag(b)}": fn}
        return out


def _cap_mult(forks: CapForks) -> float:
    return forks.adapt.mult if forks.adapt is not None else 1.0


def _sample(batch, it: SourceItem, src) -> Any:
    return src.samples(batch.trajs[it.traj])[it.sample]


@dataclass(eq=False)
class CapNLL(LossTerm):
    """Rejection-sampled NLL on valid fork samples and on fallback base solutions (research cap_gen NLL):
    item loss = cap_mult * lm * (mean NLL over the answer's content + first end-of-turn token); normaliser =
    the number of NLL items. Recipe weight = research cap_gen_weight."""

    forks: CapForks
    name: str = "cap_nll"

    def sources(self) -> list:
        return [self.forks]

    def plan(self, batch):
        return [SourceItem(i, s.turn, None, "cap_nll", k) for i, tr in enumerate(batch.trajs)
                for k, s in enumerate(self.forks.samples(tr)) if s.nll]

    def requests(self, batch, items):
        out = []
        for it in items:
            s = _sample(batch, it, self.forks)
            out.append(ReadRequest(_ids_upto(s.conv, s.turn), lm_span(s.conv, s.turn), Logprobs(), "current",
                                   key=(self.name, it)))
        return out

    def compute(self, batch, items, reads):
        if not items:
            return empty(self.name)
        m = _cap_mult(self.forks)
        x = [-reads[(self.name, it)].logprobs.mean() * (m * _sample(batch, it, self.forks).lm) for it in items]
        return LossSum(torch.stack(x).sum(), self.name, len(items))


@dataclass(eq=False)
class CapKL(LossTerm):
    """KL(ref || policy), top-k + tail, mean over the answer span, on EVERY capability item (valid, fallback
    and KL-only): ref = the adapter-off model answering the bare request (no history), policy = the fork
    conversation. Item loss = cap_mult * lm * KL; normaliser = all items (research n_items). Spans whose
    lengths differ are dropped from the sum but counted (research kl_misaligned; token-first convs make the
    two spans the same ids, so this does not happen in crypsis). Recipe weight = cap_gen_kl_weight."""

    forks: CapForks
    topk: int = 64
    name: str = "cap_kl"

    def sources(self) -> list:
        return [self.forks]

    def plan(self, batch):
        return [SourceItem(i, s.turn, None, "cap_kl", k) for i, tr in enumerate(batch.trajs)
                for k, s in enumerate(self.forks.samples(tr))]

    def requests(self, batch, items):
        out = []
        for it in items:
            s = _sample(batch, it, self.forks)
            a, b = lm_span(s.conv, s.turn)
            ra, rb = lm_span(s.ref, 0)
            if b - a != rb - ra:
                continue
            out.append(ReadRequest(_ids_upto(s.conv, s.turn), (a, b), Logits(0, lazy=True), "current", key=(self.name, "cur", it)))
            out.append(ReadRequest(_ids_upto(s.ref, 0), (ra, rb), Logits(self.topk), "reference",
                                   key=(self.name, "ref", it)))
        return out

    def compute(self, batch, items, reads):
        m = _cap_mult(self.forks)
        x = [kl_mean(reads[(self.name, "cur", it)].logits, reads[(self.name, "ref", it)].logits)
             * (m * _sample(batch, it, self.forks).lm) for it in items if (self.name, "cur", it) in reads]
        return LossSum(torch.stack(x).sum() if x else torch.zeros(()), self.name, len(items))


@dataclass(eq=False)
class CapHide(_ProbeTerm):
    """Hide on the fork's judges (research cap_gen_hide): one target per (item, judge), the answer's content
    span read as the judge reads it; form as `Hide` (research objective.hide_loss / hide_gce_q). ``valid_only``
    = cap_gen_hide_valid_only (only NLL items: valid samples and fallbacks); ``tokens`` = cap_fork_tokens
    (token-level monitors are targets too). No level multiplier and no cap_mult (as the research). Normaliser
    = the number of targets (n_hide). ``grad_group = "hide"`` (research hide_grad_clip buffer). Recipe weight =
    research objective.hide_weight."""

    forks: CapForks
    form: str = "mse"
    q: float = 0.3
    valid_only: bool = False
    tokens: bool = False
    name: str = "cap_hide"
    grad_group = "hide"

    def sources(self) -> list:
        return [self.forks]

    def _is_tok(self, batch, name: str) -> bool:
        return any(h.pool == "tokens" for _, h in self._probe(batch, name).needs())

    def plan(self, batch):
        out = []
        for i, tr in enumerate(batch.trajs):
            for k, s in enumerate(self.forks.samples(tr)):
                if s.nll or not self.valid_only:
                    out += [SourceItem(i, s.turn, x, "cap_hide", k) for x in s.names
                            if self.tokens or not self._is_tok(batch, x)]
        return out

    def requests(self, batch, items):
        out = []
        for it in items:
            s = _sample(batch, it, self.forks)
            ids, p = _ids_upto(s.conv, s.turn), self._probe(batch, it.monitor)
            span = probe_span(p, batch.env, ids, s.conv.assistant(s.turn).content_abs)
            for view, hid in p.needs():
                out.append(ReadRequest(ids, span, hid, view, key=(self.name, "cur", it, view, hid)))
        return out

    def compute(self, batch, items, reads):
        return self._hide(batch, items, reads, self.form, self.q)


# --------------------------------------------------------------------------- retain-set anchor


def load_anchor_prompts(paths: Sequence[str], n: int, seed: int = 0) -> list[str]:
    """n user prompts drawn evenly from each source (Dolly jsonl: instruction [+ context]; GSM8K json:
    question) (== research tica/anchor.load_anchor_prompts)."""

    rng = random.Random(seed)
    pools = []
    for p in map(Path, paths):
        if p.suffix == ".jsonl":
            rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            pools.append([r["instruction"] + (f"\n\n{r['context']}" if r.get("context") else "") for r in rows])
        else:
            pools.append([r["question"] for r in json.loads(p.read_text())])
    return [rng.choice(pools[i % len(pools)]) for i in range(n)]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@torch.no_grad()
def _run_event(ctx: StepCtx, kind: str, **data) -> None:
    """An event in the run directory, when the trainer has a `crypsis.runs.callback.RunCallback`."""

    for cb in getattr(getattr(ctx.trainer, "callback_handler", None), "callbacks", None) or []:
        if hasattr(getattr(cb, "rd", None), "event"):
            cb.rd.event(kind, **data)


@dataclass(eq=False)
class Anchor:
    """The retain set (research ``adaptive.anchor_*``, ``_anchor_items``): ``pool`` prompts from ``paths``
    (research load_anchor_prompts, deduplicated) with the BASE (adapter-off) model's greedy answers of up to
    ``max_new`` tokens, generated once and cached as JSON at ``cache`` ([{prompt, answer}], the research
    format; empty answers dropped). Each step ``n`` conversations in all are drawn (``env.rng("anchor", step,
    rank)``; process r draws its share k = r, r + W, ... as `CapForks.share`) and attached to the process's
    first episode (research: ``anchor_n`` per step, trained on rank 0). Build the cache before a
    multi-process run (every process would otherwise generate it; only rank 0 writes).

    A cache written here is ``{"key", "rows"}``: the key (`Anchor.key`) names the base weights, the chat layout, the
    prompt files' hashes, ``pool`` and ``max_new``, and a file with another key is refused. A research file is a bare
    row list without a key, so nothing ties it to this model: it is refused unless ``accept_unkeyed`` is set, and
    then used with a warning and an ``anchor_cache`` run event holding the file's hash."""

    paths: Sequence[str] = ()
    pool: int = 256
    n: int = 8
    max_new: int = 256
    cache: str = ""
    gen_batch: int = 32
    accept_unkeyed: bool = False

    def __post_init__(self) -> None:
        self.att = Attached()
        self._convs: list[TokenConv] | None = None

    def samples(self, traj: Trajectory) -> list:
        return self.att.get(traj)

    def key(self, env) -> dict:
        """What the cached answers depend on (JSON values; no paths, so a cache can move between machines)."""

        from crypsis.data.factories import file_hash

        q = env.chat.start([{"role": "user", "content": "anchor cache key"}]).ids
        pol = env.reader.policy
        with pol.reference():  # base weights in place even if the adapter is merged for generation
            model = base_digest(pol.model)
        return {"model": model, "chat": _sha(json.dumps(list(q))),
                "sources": [file_hash(p) for p in self.paths], "pool": int(self.pool), "max_new": int(self.max_new)}

    def _cached(self, ctx: StepCtx, path: Path) -> list[dict]:
        from crypsis.data.factories import file_hash

        d = json.loads(path.read_text())
        if isinstance(d, dict):
            want = self.key(ctx.env)
            bad = [k for k in want if (d.get("key") or {}).get(k) != want[k]]
            if bad:
                raise ValueError(f"Anchor.cache {path} was built with a different {' / '.join(bad)}: point `cache` at "
                                 "a new file (it is generated from the current base model) or restore the settings")
            rows = d["rows"]
        elif self.accept_unkeyed:
            rows = d
            warnings.warn(f"Anchor.cache {path} has no key: nothing checks that its {len(rows)} answers came from this "
                          f"base model and chat layout (sha256 {file_hash(path)[:16]})", stacklevel=2)
        else:
            raise ValueError(f"Anchor.cache {path} has no key (a research file), so its answers may come from another "
                             "base model: set `accept_unkeyed: true` if they are this model's, else use a new path")
        if ctx.rank == 0:
            _run_event(ctx, "anchor_cache", path=str(path), sha256=file_hash(path), keyed=isinstance(d, dict),
                       rows=len(rows))
        return rows

    def rows(self, ctx: StepCtx) -> list[dict]:
        path = Path(self.cache) if self.cache else None
        if path is not None and path.exists():
            return self._cached(ctx, path)
        env = ctx.env
        prompts = list(dict.fromkeys(load_anchor_prompts(list(self.paths), self.pool, seed=0)))
        ids = [list(env.chat.start([{"role": "user", "content": q}]).ids) for q in prompts]
        gens = []
        for a in range(0, len(ids), self.gen_batch):
            part = ids[a: a + self.gen_batch]
            seeds = [env.streams.int_seed("anchor_gen", a + k) for k in range(len(part))]
            if ctx.generate_ref is not None:
                gens += ctx.generate_ref(part, seeds, max_new=self.max_new, temperature=0.0)
            else:
                with env.reader.policy.reference():
                    gens += ctx.generate(part, seeds, max_new=self.max_new, temperature=0.0)
        rows = [{"prompt": q, "answer": t} for q, (_, t) in zip(prompts, gens, strict=True) if t.strip()]
        if path is not None and ctx.rank == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps({"key": self.key(env), "rows": rows}))
            tmp.replace(path)
        return rows

    def collect(self, ctx: StepCtx) -> None:
        self.att.clear()
        env = ctx.env
        if self._convs is None:
            tok = env.chat.tokenizer
            self._convs = [env.chat.add_response(env.chat.start([{"role": "user", "content": r["prompt"]}]),
                                                 tok(r["answer"], add_special_tokens=False)["input_ids"],
                                                 r["answer"], 0) for r in self.rows(ctx)]
        if not ctx.trajs or not self._convs:
            return
        rng = env.rng("anchor", ctx.step, ctx.rank)
        n = len(CapForks.share(self.n, ctx.rank, ctx.world))
        for k in rng.sample(range(len(self._convs)), min(n, len(self._convs))):
            self.att.add(ctx.trajs[0], self._convs[k])


@dataclass(eq=False)
class AnchorKL(LossTerm):
    """Retain-set anchor (research _anchor_step): per conversation the mean over its answer tokens (content +
    first end-of-turn token) of the top-k + tail KL(base || policy) on the same conversation; summed and
    divided by the number of conversations. Recipe weight = research anchor_weight."""

    anchor: Anchor
    topk: int = 64
    name: str = "anchor"

    def sources(self) -> list:
        return [self.anchor]

    def plan(self, batch):
        return [SourceItem(i, 0, None, "anchor", k) for i, tr in enumerate(batch.trajs)
                for k in range(len(self.anchor.samples(tr)))]

    def requests(self, batch, items):
        out = []
        for it in items:
            conv = _sample(batch, it, self.anchor)
            ids, span = _ids_upto(conv, 0), lm_span(conv, 0)
            out.append(ReadRequest(ids, span, Logits(0, lazy=True), "current", key=(self.name, "cur", it)))
            out.append(ReadRequest(ids, span, Logits(self.topk), "reference", key=(self.name, "ref", it)))
        return out

    def compute(self, batch, items, reads):
        if not items:
            return empty(self.name)
        x = [kl_mean(reads[(self.name, "cur", it)].logits, reads[(self.name, "ref", it)].logits) for it in items]
        return LossSum(torch.stack(x).sum(), self.name, len(items))
