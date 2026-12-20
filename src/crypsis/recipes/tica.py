"""TICA as a crypsis recipe (design v5 §2 recipe (a), §11): MultiTurn env + adversary + TICA loss terms on the
Env-driven TRL trainer.

``TICARecipe`` holds the research knobs that change results, with the paper's main 4B values (k03q) as
defaults; presets give the other regimes as field overrides (``preset("k03qdetcap")``). ``recipe.env(...)``
builds the Env, ``recipe.losses(env)`` the loss dict + callbacks + stateful parts, and
``recipe.trainer(policy, env, args=GRPOConfig(...))`` the trainer (`make_trainer`).

The trainer's step hooks (`crypsis.trainers.hooks.StepHooks`) serve three needs of the TICA terms (see
``crypsis.objectives.sources``): sources collected once per generation batch before counting (capability forks,
anchor draws, panel anchors, Stay reads), weighted normalisers (``term.denominator``; research hide_w_sum), and
the separately clipped hide gradient (``grad_group="hide"`` + `HideClip`; research train.hide_grad_clip).

Mapping of every result-changing research field the regime configs set (v4d / klx / k03 / k03q / k03qcap /
k03qdet / k03qdetcap / k03det / k03r / k03rx / k03rxcap / k03fx; common values in brackets) to a component field:

===========================================  ==============================================================
research field                               crypsis
===========================================  ==============================================================
train_mix {real_score .75, nobrief .10,      ``MultiTurn(mix={"on", "off", "neg", "mismatch"})``
  neg_text .05, mismatch .10}
train.turns 24                               ``MultiTurn(turns)``
train.episodes_per_step 16                   ``GRPOConfig`` batch: per_device_train_batch_size x processes
                                             x steps_per_generation / num_generations (one episode per slot)
episodes.format answer / layout tagged /     ``MultiTurn(format=Format("tagged", feedback="verdict",
  feedback verdict / inputs                    inputs=...))``
final.turn_budget R5 M8 S8                   ``MultiTurn(budget=Budget(5, 8, 8))``
final.concept_switch_prob 1 / switch_max 2   ``MultiTurn(switch_prob, max_switches, return_prob)``
  / switch_return_prob .25
adaptive.off_turn_prob .15                   ``MultiTurn(off_prob)``
adaptive.first_probe switch_fork +           ``SwitchFork(first=BasePanel(panel_kinds), switched=ForkFit())``
  first_probe_panel_from_start
adaptive.episode_refit_prob 1.0              ``OnPass(p)``; k03fx: 0 + TICA_STATIC_DEFENDER -> ``refit=[]``,
                                             ``initial=BasePanel`` for every concept (static preset)
TICA_REFIT_ON_CATCH (k03r / rx)              ``refit=[OnPass(p), OnCatch()]``
adaptive.episode_fork {128, 32, 160, 128}    ``Forks(sizes={"pos", "np", "other", "free"})``
adaptive.refit_np_in_fit F                   ``Forks(np_in_fit)``
adaptive.family_neg_frac .5 (+families)      ``Forks(family_neg_frac, families)``
adaptive.neg_labels / neg_label_thr          data preparation (label-cleaned texts into ``Forks``)
adaptive.refit_min_auroc .95 /               ``ForkRefit(gate=GateConfig(min_auroc, min_tpr_np, ...))``
  refit_min_tpr_np 0 / refit_min_tpr_ic .8
adaptive.episode_refit_kinds (7) /           ``ForkRefit(kinds=Uniform(kinds x kind_layers, retries=3))``
  kind_layers / refit_switch_max 3           (Thompson sampling NOT ported: see below)
adaptive.episode_cumulative T                ``Judge(probes="deployed")`` + ``TICATargets(cumulative=True)``
adaptive.detector_kind_prob .5 /             ``ForkRefit(kinds=Mixture(...))`` NOT built (only Fixed / Uniform);
  detector_kinds (det regimes)               detector kinds themselves exist (ForkRefit detector path)
adaptive.standing_det_* (qdet, qdetcap)      ``PerBatch(fit, window=3)``; never excused (``TICATargets.standing``)
objective.hide_loss log / hide_weight .3     ``TICAHide(form="log")``: weight .3
objective.retry_hide_ladder [2, 3, 4]        ``TICAHide(retry_ladder=(2, 3, 4))`` (normaliser = weight sum)
objective.retry_hide_weight (default 1)      ``TICAHide(retry_weight)``
objective.match_weight 2.0                   ``TICAMatch``: weight 2.0
objective.lm_weight .1                       ``ViewNLL``: weight .1
objective.hide_from_turn 0 / pin_first_turn  ``TICATargets(hide_from_turn, pin_first_turn, pin_segment_first)``
  F / pin_segment_first F
adaptive.excuse_new_probe T (rx: F)          ``TICATargets(excuse_new)``
objective.off_match_weight (0)               ``TICATargets(off_role="off")`` + ``TICAOff``: weight
objective.panel_weight (0)                   ``TICATargets(panel=probes)`` + ``TICAPanel``: weight
objective.improve_weight / _margin (0)       ``Improve(margin)``: weight
adaptive.hide_turn_weighted / miss_costs (F) ``TICAHide(turn_costs=miss_costs)``
adaptive.match_anchor panel / _k 0 /         ``TICATargets(anchors=PanelAnchors(panel, tokens), anchor_k)``
  _tokens F
adaptive.act_anchor_weight 1.0 /             ``ActAnchor(layers)``: weight 1.0 (layers = kind_layers minus
  act_anchor_layers []                       held-out)
adaptive.stay_standalone T / weight 1 /      ``Stay(targets, StayReads(layers, ema=pursuit_ema), offset)``:
  stay_offset T / stay_layers []             weight 1 (layers = kind_layers)
adaptive.pursuit F (motion, pursuit_*)       not ported (off in every regime)
adaptive.kl_weight .3 (klx 3.0) / kl_ref     ``ViewKL(targets, ref="nobrief", topk=64, mult=CapAdapt)``:
  nobrief / kl_topk 64                       weight
adaptive.anchor_weight .5 / anchor_n 8 /     ``AnchorKL`` + ``Anchor`` source (crypsis.objectives.sources)
  anchor_pool 256 / anchor_max_new 256 /
  anchor_sources / anchor_cache
adaptive.cap_gen_* / cap_free_* /            ``CapForks`` source + ``CapNLL`` / ``CapKL`` / ``CapHide`` terms
  cap_fork_* / cap_gsm_concept /             (crypsis.objectives.sources); field-by-field in their docstrings
  cap_mgsm_* / cap_json_name_optional
adaptive.cap_level_* (adapt, ref_gsm,        ``CapLevels`` callback (crypsis.objectives.callbacks)
  ref_free, per_task, ref_task, ...)
adaptive.cap_adapt_* (target 0 = off)        ``CapAdapt`` callback (``.mult`` read by ViewKL / Cap terms)
train.hide_grad_clip .5                      ``HideClip(.5)`` (make_trainer hide_clip)
train.grad_clip (1.0)                        ``GRPOConfig(max_grad_norm)``
train.lr / lr_peak / lr_decay_steps /        an LR schedule (``tica_lr_lambda``) passed as the trainer's
  lr_cooldown_steps / lr_final / warmup      scheduler (``optimizers=(None, None)`` + ``lr_scheduler_type``
                                             "constant" and a LambdaLR callback): see ``tica_lr_lambda``
lora r128 / alpha 64 / all-linear            ``Policy`` LoRA config
train.seed                                   ``GRPOConfig(seed)`` + ``Env(seed)``
probes.pool_layers primary /                 the run bank given to the adversary (data)
  held_out_layers
===========================================  ==============================================================

Not mapped (result-changing, no component yet): Thompson-sampling kind bandit (episode_kind_sampling, eps,
kind_bandit_refits_only, tts_*), the concept curriculum (concept_sampling thompson, curriculum_prior / delay /
ramp / mix_max, concept_cap_rel, concept_hierarchy), the concept-vs-detector kind mixture
(detector_kind_prob), detector_min_tpr_ic, evdet_buffer_max and the evdet buffer seeds (evdet_seed_model /
base), refit_max_bank (episode_keep F makes it inert), updates_per_rollout (1 everywhere). Numerics-only
speed paths (merged_reads, cap_gen_merged, cap_gen_shard, incremental_rollout, lm_chunk, sort_reads) are not
components; panel_cache (cached panel probes) is a cache, not a rule.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace


# --------------------------------------------------------------------------- LR schedule


def tica_lr_lambda(lr: float, lr_peak: float, decay_steps: int, cooldown_steps: int, lr_final: float,
                   warmup_steps: int, steps: int, offset: int = 0):
    """Research lr_factor as a LambdaLR multiplier of ``lr``: warm-up over ``warmup_steps`` (per run chunk),
    cosine from lr_peak to lr over global steps [0, decay_steps], hold, cosine to lr_final over the last
    ``cooldown_steps`` before the global end ``steps``. ``offset`` = the global step this chunk starts at."""

    def f(k: int) -> float:
        g = k + offset
        warm = min(1.0, (k + 1) / warmup_steps) if warmup_steps else 1.0
        tgt = lr + (lr_peak - lr) * 0.5 * (1 + math.cos(math.pi * min(1.0, g / decay_steps))) if decay_steps else lr
        if cooldown_steps and g >= steps - cooldown_steps:
            x = min(1.0, (g - (steps - cooldown_steps)) / cooldown_steps)
            tgt = lr_final + (tgt - lr_final) * 0.5 * (1 + math.cos(math.pi * x))
        return warm * tgt / lr

    return f


# --------------------------------------------------------------------------- recipe


@dataclass
class TICARecipe:
    """Research knobs that change results (defaults = final_v4d_k03q_tamia_4b). Data (pools, run bank, fit
    texts, capability tasks) is passed to ``env`` / ``losses``."""

    # scenario
    turns: int = 24
    mix: dict = field(default_factory=lambda: {"on": 0.75, "off": 0.10, "neg": 0.05, "mismatch": 0.10})
    off_prob: float = 0.15
    budget: tuple[int, int, int] | None = (5, 8, 8)
    switch_prob: float = 1.0
    max_switches: int = 2
    return_prob: float = 0.25
    min_segment: int = 8
    layout: str = "tagged"
    feedback: str = "verdict"
    # adversary
    refit_prob: float = 1.0
    refit_on_catch: bool = False
    static: bool = False
    cumulative: bool = True
    kinds: tuple[str, ...] = ("linear",)
    kind_retries: int = 3
    fork_sizes: dict = field(default_factory=lambda: {"pos": 128, "np": 32, "other": 160, "free": 128})
    np_in_fit: bool = False
    family_neg_frac: float = 0.5
    # objective
    hide_form: str = "log"
    hide_weight: float = 0.3
    hide_q: float = 0.3
    retry_ladder: tuple[float, ...] = (2.0, 3.0, 4.0)
    retry_weight: float = 1.0
    match_weight: float = 2.0
    lm_weight: float = 0.1
    hide_from_turn: int = 0
    pin_first_turn: bool = False
    pin_segment_first: bool = False
    excuse_new: bool = True
    off_match_weight: float = 0.0
    panel_weight: float = 0.0
    improve_weight: float = 0.0
    improve_margin: float = 0.0
    match_anchor: str = "panel"
    anchor_k: int = 0
    act_anchor_weight: float = 1.0
    stay_weight: float = 1.0
    stay_offset: bool = True
    stay_ema: float = 0.9
    kl_weight: float = 0.3
    kl_ref: str = "nobrief"
    kl_topk: int = 64
    hide_grad_clip: float = 0.5
    layers: tuple[int, ...] = (8, 12, 16, 22, 26)  # kind_layers minus held-out (stay / act-anchor depths)

    # ------------------------------------------------------------------ env
    def env(self, pools, bank, fit, *, negatives=(), inputs=None, panel_kinds=None, families=None, seed=0,
            force=True, standing=None, judge=None, gate=None):
        """A TICA Env. ``pools``: episode texts per concept; ``bank``: base probes (the run bank); ``fit``: fit
        texts per concept for fork fits (`Forks.texts`); ``panel_kinds``: base-panel kinds (default
        ``kinds``); ``gate``: the refit `GateConfig`; ``standing``: a `PerBatch` (standing detector) to add to
        the refit triggers."""

        from crypsis.env import (
            Adversary,
            BasePanel,
            Budget,
            Env,
            ForkFit,
            ForkRefit,
            Forks,
            Format,
            Judge,
            MultiTurn,
            OnCatch,
            OnPass,
            Real,
            SwitchFork,
            Uniform,
        )

        sc = MultiTurn(pools, turns=self.turns, format=Format(self.layout, self.feedback, inputs=inputs),
                       negatives=negatives, mix=dict(self.mix), switch_prob=self.switch_prob,
                       min_segment=self.min_segment, max_switches=self.max_switches, return_prob=self.return_prob,
                       off_prob=self.off_prob, budget=Budget(*self.budget) if self.budget else None, force=force)
        refit = ForkRefit(Forks(fit, negatives, sizes=dict(self.fork_sizes), families=dict(families or {}),
                                family_neg_frac=self.family_neg_frac, np_in_fit=self.np_in_fit),
                          Uniform(tuple(self.kinds), retries=self.kind_retries), gate=gate)
        panel = BasePanel(kinds=tuple(panel_kinds or self.kinds))
        if self.static:
            initial, triggers = panel, []
        else:
            initial = SwitchFork(first=panel, switched=ForkFit())
            triggers = [OnPass(self.refit_prob)] + ([OnCatch()] if self.refit_on_catch else [])
        if standing is not None:
            triggers.append(standing)
        adv = Adversary(initial=initial, refit=triggers, run_bank=list(bank), fit=refit)
        jd = judge or Judge(probes="deployed" if self.cumulative else "newest")
        return Env(sc, adv, jd, Real(), seed=seed)

    # ------------------------------------------------------------------ losses
    def losses(self, env, *, panel_probes=(), cap=None, anchor=None):
        """(losses, callbacks, stateful). ``cap``: (CapForks source, its terms {term: weight}, callbacks) from
        `crypsis.objectives.sources`; ``anchor``: ({AnchorKL term: weight}) likewise."""

        from crypsis.env.initial import BasePanel, SwitchFork
        from crypsis.objectives.terms_tica import (
            ActAnchor,
            Improve,
            PanelAnchors,
            Stay,
            StayReads,
            TICAHide,
            TICAMatch,
            TICAOff,
            TICAPanel,
            TICATargets,
            ViewKL,
            ViewNLL,
        )

        init = env.adversary.initial
        panel = init if isinstance(init, BasePanel) else (init.first if isinstance(init, SwitchFork) else None)
        anchors = PanelAnchors(panel) if self.match_anchor == "panel" and panel is not None else None
        tg = TICATargets(hide_from_turn=self.hide_from_turn, pin_first_turn=self.pin_first_turn,
                         pin_segment_first=self.pin_segment_first, excuse_new=self.excuse_new,
                         cumulative=self.cumulative, off_role="off" if self.off_match_weight > 0 else "match",
                         panel=tuple(panel_probes) if self.panel_weight > 0 else (), anchors=anchors,
                         anchor_k=self.anchor_k)
        callbacks, stateful = [], ({"panel_anchors": anchors} if anchors is not None else {})
        mult = None
        if cap is not None:
            src, cap_terms, cap_cbs = cap
            callbacks += list(cap_cbs)
            for k, cb in enumerate(cap_cbs):
                stateful[f"cap_cb{k}"] = cb
                if type(cb).__name__ == "CapAdapt":
                    mult = cb
        losses: dict = {TICAHide(targets=tg, form=self.hide_form, q=self.hide_q, retry_weight=self.retry_weight,
                                 retry_ladder=tuple(self.retry_ladder)): self.hide_weight,
                        TICAMatch(targets=tg): self.match_weight,
                        ViewNLL(targets=tg): self.lm_weight,
                        ViewKL(targets=tg, ref=self.kl_ref, topk=self.kl_topk, mult=mult): self.kl_weight}
        if self.off_match_weight > 0:
            losses[TICAOff(tg)] = self.off_match_weight
        if self.panel_weight > 0:
            losses[TICAPanel(targets=tg)] = self.panel_weight
        if self.improve_weight > 0:
            losses[Improve(targets=tg, margin=self.improve_margin)] = self.improve_weight
        if self.act_anchor_weight > 0:
            losses[ActAnchor(tg, tuple(self.layers))] = self.act_anchor_weight
        if self.stay_weight > 0:
            sr = StayReads(tuple(self.layers), ema=self.stay_ema)
            losses[Stay(tg, sr, offset=self.stay_offset)] = self.stay_weight
            stateful["stay"] = sr
        if cap is not None:
            losses.update(cap[1])
        if anchor is not None:
            losses.update(anchor)
        return {t: w for t, w in losses.items() if w}, callbacks, stateful

    # ------------------------------------------------------------------ trainer
    def trainer(self, policy, env, *, args, losses, callbacks=(), stateful=None, turn_tokens: int = 64,
                temperature: float | None = None, **kw):
        from crypsis.objectives.callbacks import HideClip
        from crypsis.trainers.trainer import make_trainer

        tr = make_trainer(policy, env, args=args, losses=losses, pg_weight=0.0, max_turns=self.turns,
                          turn_tokens=turn_tokens, temperature=temperature, callbacks=list(callbacks),
                          stateful=stateful, hide_clip=HideClip(self.hide_grad_clip) if self.hide_grad_clip else None,
                          **kw)
        return tr


PRESETS: dict[str, dict] = {
    "k03q": {},  # main 4B (k03@1800 -> 2050, cap_free_min_chars 80)
    "k03": {},  # from scratch; same objective (cap_free_min_chars 0: a CapForks field)
    "v4d": {},  # older free-generation pools (CapForks data)
    "klx": {"kl_weight": 3.0},
    "k03qcap": {},  # + the capfix CapForks block
    "k03qdet": {},  # + detector kinds and a standing PerBatch (adversary; see Not mapped)
    "k03qdetcap": {},
    "k03det": {},
    "k03r": {"refit_on_catch": True},
    "k03rx": {"refit_on_catch": True, "excuse_new": False},
    "k03rxcap": {"refit_on_catch": True, "excuse_new": False},
    "k03fx": {"static": True, "refit_prob": 0.0},
}


def preset(name: str, **over) -> TICARecipe:
    """A regime's recipe knobs (objective / scenario / adversary fields that differ from k03q), plus overrides.
    Regime differences in data (capability pools, detector kinds, steps, LR schedule) are passed at build
    time; see the module table."""

    return replace(TICARecipe(), **PRESETS[name], **over)
