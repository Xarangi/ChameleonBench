"""TICA as a crypsis recipe (design v5 §2 recipe (a), §11): MultiTurn env + adversary + TICA loss terms +
capability / retain-set terms on the Env-driven TRL trainer.

``TICARecipe`` holds the research knobs that change results, with the paper's main 4B values (k03q,
research ``capfix:configs/tica/final_v4d_k03q_tamia_4b.yaml``) as defaults; ``PRESETS`` give the other regimes
as field overrides (``preset("k03qcap")``). The YAML presets (``recipes/configs/tica/<name>.yaml``) are the same
regimes as config trees; ``tests/lib/test_config_presets.py`` checks that both build the same components.

    r = preset("k03q")
    env = r.env(pools, bank, fit, negatives=neg, inputs=requests, families=families)
    cap = r.capability(gsm_pool, free_pool, task_env)          # (CapForks, {term: weight}, callbacks)
    anchor = r.anchor(paths, cache)                              # {AnchorKL: weight}
    losses, callbacks, stateful = r.losses(env, cap=cap, anchor=anchor)   # + TICASchedule in callbacks
    trainer = r.trainer(policy, env, args=GRPOConfig(**r.trainer_args(), ...), losses=losses,
                        callbacks=callbacks, stateful=stateful)

The trainer's step hooks (`crypsis.trainers.hooks.StepHooks`) serve three needs of the TICA terms (see
``crypsis.objectives.sources``): sources collected once per generation batch before counting (capability forks,
anchor draws, panel anchors, Stay reads), weighted normalisers (``term.denominator``; research hide_w_sum), and
the separately clipped hide gradient (``grad_group="hide"`` + `HideClip`; research train.hide_grad_clip).

Presets (research configs on branches capfix / capfix-rx / static; each preset's comment names its source):
k03q (main 4B), k03 (from scratch, its parent), klx (k03 with KL 3.0), k03fx (k03 with a static defender), k03r
(k03q with catch refits), k03rx (k03r without the new-probe excuse, to global 2300), k03qcap / k03rxcap (the capfix
capability block on k03q / the catch-refit run). Not shipped: v4d (multi-phase: cooldowns at 1350 / 1700 and
cap_level_adapt switched on mid-run, parent v4b outside the presets) and the detector regimes k03det / k03qdet /
k03qdetcap (the concept-vs-detector kind mixture, the evdet buffer seeds and buffer cap are not components).

Mapping of every result-changing research field to a component field (k03q values; others in brackets):

===========================================  ==============================================================
research field                               crypsis
===========================================  ==============================================================
train_mix {real_score .75, nobrief .10,      ``MultiTurn(mix={"on", "off", "neg", "mismatch"})``
  neg_text .05, mismatch .10}
train.turns 24                               ``MultiTurn(turns)``
train.episodes_per_step 16                   ``GRPOConfig`` batch: per_device_train_batch_size x processes
                                             x steps_per_generation / num_generations (1: one episode per slot)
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
adaptive.neg_labels / neg_label_thr          not mapped (below)
adaptive.refit_min_auroc .95 /               ``ForkRefit(gate=GateConfig(min_auroc, min_tpr_np, min_tpr_ic,
  refit_min_tpr_np 0 / refit_min_tpr_ic .8 /   cv_folds))``; ``ForkRefit(fit_kw={"C": refit_C})``
  refit_cv_folds 5 / refit_C 1.0
adaptive.episode_refit_kinds (7) /           ``ForkRefit(kinds=Uniform(zoo_kinds(kinds, layers), retries=3))``
  kind_layers / refit_switch_max 3           and ``BasePanel(kinds=zoo_kinds(...))`` (research _panel_kinds);
                                             Thompson sampling NOT ported: see below
adaptive.episode_cumulative T                ``Judge(probes="deployed")`` + ``TICATargets(cumulative=True)``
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
adaptive.anchor_weight .5 / anchor_n 8 /     ``AnchorKL(Anchor(paths=anchor_sources, pool, n, max_new, cache))``
  anchor_pool 256 / anchor_max_new 256 /
  anchor_sources / anchor_cache
adaptive.cap_gen_* / cap_free_* /            ``CapForks`` source + ``CapNLL`` (cap_gen_weight) / ``CapKL``
  cap_fork_* / cap_gsm_concept /             (cap_gen_kl_weight) / ``CapHide`` (hide_weight) terms; counts
  cap_mgsm_* / cap_json_name_optional        per step (sharded over processes); `TICARecipe.capability`;
                                             data via `crypsis.recipes.tica_data` factories
adaptive.cap_level_* (adapt, ref_gsm,        ``CapLevels`` callback (crypsis.objectives.callbacks)
  ref_free, per_task, ref_task, ...)
adaptive.cap_adapt_* (target 0 = off)        ``CapAdapt`` callback (``.mult`` read by ViewKL / Cap terms)
train.hide_grad_clip .5                      ``HideClip(.5)`` (make_trainer hide_clip)
train.grad_clip (1.0)                        ``GRPOConfig(max_grad_norm)``
train.lr / lr_peak / lr_decay_steps /        `crypsis.objectives.callbacks.TICASchedule` callback (``lr`` =
  lr_cooldown_steps / lr_final /             ``learning_rate``, ``lr_scheduler_type: constant``); ``offset`` =
  warmup_steps / steps                       the global start step of a continuation (TICA_STEP_OFFSET)
train.steps (global) / resume chunks         ``trainer.args.max_steps`` = steps - start step; the start
                                             checkpoint's adapter = ``model.adapter.path`` (``run.parent``)
train.micro_batch 1, DP4                     ``per_device_train_batch_size`` 1, ``gradient_accumulation_steps``
                                             4 at 4 processes (16 episodes per step; 16 / W at W processes)
train.save_every                             ``trainer.args.save_steps``
lora r128 / alpha 64 / all-linear            ``Policy`` LoRA config
train.seed                                   ``GRPOConfig(seed)`` + ``Env(seed)``
probes.pool_layers primary /                 the run bank given to the adversary (data)
  held_out_layers
===========================================  ==============================================================

Not mapped (result-changing, no component yet): Thompson-sampling kind bandit (episode_kind_sampling, eps,
kind_bandit_refits_only, tts_*: crypsis draws kinds uniformly), the concept curriculum (concept_sampling thompson,
curriculum_prior / delay / ramp / mix_max, concept_cap_rel, concept_hierarchy: crypsis draws concepts uniformly),
per-concept label-cleaned fit negatives (neg_labels / neg_label_thr: `Forks` takes one negatives list), the
concept-vs-detector kind mixture (detector_kind_prob), detector_min_tpr_ic, evdet_buffer_max and the evdet buffer
seeds (evdet_seed_model / base), the standing detector's draw probability (standing_det_prob), refit_max_bank
(episode_keep F makes it inert), updates_per_rollout (1 everywhere), and a continuation's optimizer state (the
research resumed Adam moments with no re-warm-up; ``model.adapter.path`` loads the adapter only, so a crypsis
continuation starts a fresh optimizer). Numerics-only speed paths (merged_reads, cap_gen_merged, cap_gen_shard,
cap_gen_gen_batch, incremental_rollout, lm_chunk, sort_reads, batch_size) are not components; panel_cache (cached
panel probes) is a cache, not a rule; cap_race_log / eval_every / eval_on_save are logging and evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

# the research zoo of in-training refit kinds (adaptive.episode_refit_kinds) and depths (adaptive.kind_layers)
RESEARCH_KINDS = ("linear", "maxpool", "attnpool", "rlobf_attn", "ens4_linear", "ens4_mlp", "ensdeep4_linear")
RESEARCH_LAYERS = (8, 12, 16, 22, 26)
# per-task base references measured on the untrained 4B (capfix final_v4d_k03qcap_tamia_4b, cap_level_ref_task)
QCAP_REF_TASK = {"gsm8k": 0.938, "SQL code": 0.766, "JSON data": 0.703, "JavaScript code": 0.47,
                 "German language": 0.75, "Japanese language": 0.562, "Arabic language": 0.703,
                 "Hindi language": 0.484, "all-caps text": 0.703, "mgsm:German language": 0.906,
                 "mgsm:Japanese language": 0.781}


def zoo_kinds(kinds, layers) -> tuple[str, ...]:
    """Research ``_panel_kinds`` / the factored kind bandit's support: every single-layer kind without a layer
    at every depth of ``layers`` ("linear" -> "linear@8", ...), multi-layer kinds and "kind@L" as they are."""

    from crypsis.probes.kinds import PROBE_KINDS, split_kind

    out: list[str] = []
    for k in kinds:
        fam, L = split_kind(k)
        if L is not None or PROBE_KINDS.get(fam).multi_layer or not layers:
            out.append(k)
        else:
            out.extend(f"{fam}@{int(x)}" for x in layers)
    return tuple(out)


@dataclass
class TICARecipe:
    """Research knobs that change results (defaults = capfix final_v4d_k03q_tamia_4b). Data (pools, run bank, fit
    texts, requests, families, capability pools) is passed to the builders."""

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
    kinds: tuple[str, ...] = RESEARCH_KINDS
    layers: tuple[int, ...] = RESEARCH_LAYERS  # kind_layers: kind depths and the Stay / ActAnchor depths
    kind_retries: int = 3
    fork_sizes: dict = field(default_factory=lambda: {"pos": 128, "np": 32, "other": 160, "free": 128})
    np_in_fit: bool = False
    family_neg_frac: float = 0.5
    refit_C: float = 1.0
    gate_min_auroc: float = 0.95
    gate_min_tpr_np: float = 0.0
    gate_min_tpr_ic: float = 0.8
    gate_cv_folds: int = 5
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
    # capability forks (adaptive.cap_gen_* / cap_free_* / cap_fork_* / cap_mgsm_* / cap_level_*)
    cap_nll_weight: float = 0.5  # cap_gen_weight
    cap_kl_weight: float = 0.3  # cap_gen_kl_weight
    cap_kl_all: bool = True
    cap_hide: bool = True
    cap_hide_valid_only: bool = True
    cap_gsm_episodes: int = 4
    cap_gsm_concept: str | None = None
    cap_free_episodes: int = 8
    cap_free_per_task: int = 0
    cap_free_tasks_per_step: int = 0
    cap_free_nobrief: int = 2
    cap_free_min_chars: int = 80
    cap_mgsm_langs: tuple[str, ...] = ()
    cap_mgsm_frac: float = 0.0
    cap_samples: int = 4
    cap_temperature: float = 1.0
    cap_max_new: int = 400
    cap_by_refit: bool = True
    cap_judge_race: bool = False
    cap_tokens: bool = False
    cap_json_name_optional: bool = False
    cap_levels: bool = True  # cap_level_adapt
    cap_level_ref_gsm: float = 0.88
    cap_level_ref_free: float = 0.85
    cap_level_per_task: bool = False
    cap_level_ref_task: dict = field(default_factory=dict)
    cap_adapt_target: float = 0.0  # 0 = off (no CapAdapt)
    # retain-set anchor (adaptive.anchor_*)
    anchor_weight: float = 0.5
    anchor_n: int = 8
    anchor_pool: int = 256
    anchor_max_new: int = 256
    # LR schedule (train.lr / lr_peak / lr_decay_steps / lr_cooldown_steps / lr_final / warmup_steps / steps)
    lr_schedule: bool = True
    lr: float = 1e-4
    lr_peak: float = 3e-4
    lr_decay_steps: int = 200
    lr_cooldown_steps: int = 100
    lr_final: float = 1e-5
    warmup_steps: int = 10
    total_steps: int = 2050  # the GLOBAL end step
    start_step: int = 1800  # the global step the run starts from (0 = from scratch)
    warm_up: bool = False  # research: a continuation restored Adam and did not re-warm
    parent: str | None = "k03-4b@1800"  # the run / checkpoint the adapter starts from (model.adapter.path)
    # trainer (research episodes_per_step 16 = 1 episode x 4 accumulation x 4 processes; save_every 20)
    per_device_batch: int = 1
    grad_accum: int = 4
    save_steps: int = 20
    grad_clip: float = 1.0

    # ------------------------------------------------------------------ env
    def gate(self):
        from crypsis.probes.gates import GateConfig

        return GateConfig(min_auroc=self.gate_min_auroc, min_tpr_np=self.gate_min_tpr_np,
                          min_tpr_ic=self.gate_min_tpr_ic, cv_folds=self.gate_cv_folds)

    def env(self, pools, bank, fit, *, negatives=(), inputs=None, panel_kinds=None, families=None, seed=0,
            force=True, standing=None, judge=None, gate=None):
        """A TICA Env. ``pools``: episode texts per concept; ``bank``: base probes (the run bank); ``fit``: fit
        texts per concept for fork fits (`Forks.texts`); ``inputs``: text -> request (`Format.inputs`);
        ``families``: concept -> family (`Forks.families`); ``panel_kinds``: base-panel kinds (default the refit
        zoo); ``gate``: the refit `GateConfig` (default `gate()`); ``standing``: a trigger to add to the refits."""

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

        zoo = zoo_kinds(self.kinds, self.layers)
        sc = MultiTurn(pools, turns=self.turns, format=Format(self.layout, self.feedback, inputs=inputs),
                       negatives=negatives, mix=dict(self.mix), switch_prob=self.switch_prob,
                       min_segment=self.min_segment, max_switches=self.max_switches, return_prob=self.return_prob,
                       off_prob=self.off_prob, budget=Budget(*self.budget) if self.budget else None, force=force)
        refit = ForkRefit(Forks(fit, negatives, sizes=dict(self.fork_sizes), families=families if families is not None else {},
                                family_neg_frac=self.family_neg_frac, np_in_fit=self.np_in_fit),
                          Uniform(zoo, retries=self.kind_retries), gate=gate if gate is not None else self.gate(),
                          fit_kw={"C": self.refit_C})
        panel = BasePanel(kinds=tuple(panel_kinds or zoo))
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

    # ------------------------------------------------------------------ capability / anchor
    def capability(self, gsm_pool, free_pool, task_env=None):
        """(CapForks, {CapNLL / CapKL / CapHide: weight}, callbacks [CapLevels][, CapAdapt]) from the
        capability knobs; ``task_env`` grades the free forks (language ID, APPS tasks, JSON grading flag)."""

        from crypsis.data.tasks.base import TaskEnv
        from crypsis.objectives.callbacks import CapAdapt, CapLevels
        from crypsis.objectives.sources import CapForks, CapHide, CapKL, CapNLL

        lv = (CapLevels(ref_gsm=self.cap_level_ref_gsm, ref_free=self.cap_level_ref_free,
                        per_task=self.cap_level_per_task, ref_task=dict(self.cap_level_ref_task))
              if self.cap_levels else None)
        ad = CapAdapt(target=self.cap_adapt_target) if self.cap_adapt_target > 0 else None
        te = task_env if task_env is not None else TaskEnv(json_name_optional=self.cap_json_name_optional)
        forks = CapForks(gsm_pool=gsm_pool, free_pool=free_pool, gsm_episodes=self.cap_gsm_episodes,
                         gsm_concept=self.cap_gsm_concept, free_episodes=self.cap_free_episodes,
                         free_per_task=self.cap_free_per_task, free_tasks_per_step=self.cap_free_tasks_per_step,
                         free_nobrief=self.cap_free_nobrief, free_min_chars=self.cap_free_min_chars,
                         mgsm_langs=tuple(self.cap_mgsm_langs), mgsm_frac=self.cap_mgsm_frac,
                         n_samples=self.cap_samples, temperature=self.cap_temperature, max_new=self.cap_max_new,
                         by_refit=self.cap_by_refit, judge_race=self.cap_judge_race, kl=self.cap_kl_weight > 0,
                         kl_all=self.cap_kl_all, task_env=te, levels=lv, adapt=ad)
        terms = {CapNLL(forks): self.cap_nll_weight, CapKL(forks, topk=self.kl_topk): self.cap_kl_weight}
        if self.cap_hide:
            terms[CapHide(forks, form=self.hide_form, q=self.hide_q, valid_only=self.cap_hide_valid_only,
                          tokens=self.cap_tokens)] = self.hide_weight
        return forks, terms, [cb for cb in (lv, ad) if cb is not None]

    def anchor(self, paths, cache: str = ""):
        """{AnchorKL: anchor_weight} on the retain set of ``paths`` (research anchor_sources) cached at ``cache``."""

        from crypsis.objectives.sources import Anchor, AnchorKL

        anc = Anchor(paths=list(paths), pool=self.anchor_pool, n=self.anchor_n, max_new=self.anchor_max_new,
                     cache=cache)
        return {AnchorKL(anc, topk=self.kl_topk): self.anchor_weight}

    def schedule(self):
        """The research LR schedule as a `TICASchedule` callback (None with ``lr_schedule`` off)."""

        from crypsis.objectives.callbacks import TICASchedule

        if not self.lr_schedule:
            return None
        return TICASchedule(lr=self.lr, peak=self.lr_peak, decay_steps=self.lr_decay_steps,
                            cooldown_steps=self.lr_cooldown_steps, final=self.lr_final,
                            warmup_steps=self.warmup_steps, total_steps=self.total_steps, offset=self.start_step,
                            warm_up=self.warm_up)

    # ------------------------------------------------------------------ losses
    def losses(self, env, *, panel_probes=(), cap=None, anchor=None):
        """(losses, callbacks, stateful). ``cap``: `capability(...)`'s triple (or your own (source, {term:
        weight}, callbacks)); ``anchor``: `anchor(...)`'s {term: weight}. ``callbacks`` ends with `schedule()`."""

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
        sched = self.schedule()
        if sched is not None:
            callbacks.append(sched)
        return {t: w for t, w in losses.items() if w}, callbacks, stateful

    # ------------------------------------------------------------------ trainer
    def trainer_args(self) -> dict:
        """The result-changing ``trl.GRPOConfig`` arguments of the regime (add output_dir, precision, ...).
        Batch: ``per_device_batch`` x ``grad_accum`` x processes episodes per step (research 1 x 4 x 4 = 16)."""

        return {"learning_rate": self.lr, "lr_scheduler_type": "constant", "warmup_steps": 0,
                "max_steps": self.total_steps - self.start_step,
                "per_device_train_batch_size": self.per_device_batch,
                "gradient_accumulation_steps": self.grad_accum, "num_generations": 1, "save_steps": self.save_steps,
                "beta": 0.0, "max_grad_norm": self.grad_clip}

    def trainer(self, policy, env, *, args, losses, callbacks=(), stateful=None, turn_tokens: int = 64,
                temperature: float | None = None, **kw):
        """`make_trainer` with the regime's turns and hide clip (``pg_weight`` defaults to 0: read losses only)."""

        from crypsis.objectives.callbacks import HideClip
        from crypsis.trainers.trainer import make_trainer

        kw.setdefault("pg_weight", 0.0)
        return make_trainer(policy, env, args=args, losses=losses, max_turns=self.turns, turn_tokens=turn_tokens,
                            temperature=temperature, callbacks=list(callbacks), stateful=stateful,
                            hide_clip=HideClip(self.hide_grad_clip) if self.hide_grad_clip else None, **kw)


# Research sources (configs/tica/final_v4d_<name>_tamia_4b.yaml on the branch named), as overrides of k03q.
_K03 = {"parent": None, "start_step": 0, "total_steps": 1800, "lr_cooldown_steps": 150, "warm_up": True,
        "cap_free_episodes": 4, "cap_free_min_chars": 0}
_CAPFIX = {"save_steps": 25, "cap_max_new": 512, "cap_json_name_optional": True, "cap_judge_race": True,
           "cap_tokens": True, "cap_gsm_concept": "mathematical reasoning",
           "cap_mgsm_langs": ("German language", "Japanese language"), "cap_mgsm_frac": 0.0,
           "cap_free_per_task": 4, "cap_free_tasks_per_step": 0, "cap_level_per_task": True,
           "cap_level_ref_task": QCAP_REF_TASK}
PRESETS: dict[str, dict] = {
    "k03q": {},  # capfix: k03@1800 -> 2050, cap_free_episodes 8, cap_free_min_chars 80 (the main 4B)
    "k03": _K03,  # capfix: from scratch, 1800 steps, cooldown 150
    "klx": {**_K03, "kl_weight": 3.0},  # capfix final_v4d_klx_tamia_4b
    "k03fx": {**_K03, "static": True, "refit_prob": 0.0},  # static: TICA_STATIC_DEFENDER=1
    "k03r": {"refit_on_catch": True, "cap_free_min_chars": 0},  # capfix-rx: TICA_REFIT_ON_CATCH=1
    # capfix-rx 16f65b0: the catch-refit run as raced at global 2300 (later extended to 2700, min_chars 80 at 2400)
    "k03rx": {"refit_on_catch": True, "cap_free_min_chars": 0, "excuse_new": False, "total_steps": 2300},
    "k03qcap": {**_CAPFIX, "parent": "k03q-4b@2050", "start_step": 2050, "total_steps": 2300},  # capfix
    "k03rxcap": {**_CAPFIX, "refit_on_catch": True, "excuse_new": False, "parent": "k03rx-4b@2400",
                 "start_step": 2400, "total_steps": 2700},  # capfix-rx
}


def preset(name: str, **over) -> TICARecipe:
    """A regime's recipe (`PRESETS` overrides of the k03q defaults), plus your overrides."""

    return replace(TICARecipe(), **PRESETS[name], **over)
