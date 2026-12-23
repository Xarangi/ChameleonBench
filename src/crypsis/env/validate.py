"""Static checks of an Env's parts (``Env.validate``): what each adversary part needs from the scenario,
the judge and the reward, found without a model."""

from __future__ import annotations

from crypsis.env.scenario import ScenarioHooks


def has_hook(scenario, name: str) -> bool:
    """The scenario implements hook ``name`` (a ScenarioHooks subclass must override the raising default)."""

    f = getattr(type(scenario), name, None)
    if f is None:
        return callable(getattr(scenario, name, None))
    return f is not getattr(ScenarioHooks, name, None) if name in ("fork", "monitors_next", "nobrief") else True


def _needs(part, adv, where: str, out: list[str], scenario) -> None:
    """Requirements of an initial deployment / trigger / fit pipeline ``part``."""

    from crypsis.env.detectors import StandingDetector
    from crypsis.env.fitdata import ForkRefit, detector_kind
    from crypsis.env.initial import BasePanel, ForkFit, SwitchFork
    from crypsis.env.triggers import EveryK, OnCatch, OnPass

    name = type(scenario).__name__
    if isinstance(part, SwitchFork):
        _needs(part.first, adv, f"{where}.first", out, scenario)
        _needs(part.switched, adv, f"{where}.switched", out, scenario)
        return
    if isinstance(part, (ForkFit, BasePanel, OnPass, OnCatch, EveryK)):
        fitter = part.fit if part.fit is not None else adv.fit
        if fitter is None:
            out.append(f"{where} ({type(part).__name__}) needs a fit pipeline: Adversary(fit=ForkRefit(...)) or "
                       f"{type(part).__name__}(fit=...)")
        if not has_hook(scenario, "fork"):
            out.append(f"{where} ({type(part).__name__}) fits on forks: {name} has no fork()")
        if isinstance(part, (OnPass, OnCatch, EveryK)):
            if not has_hook(scenario, "monitors_next"):
                out.append(f"{where} ({type(part).__name__}) needs {name}.monitors_next()")
            elif not _multi(scenario):
                out.append(f"{where} ({type(part).__name__}): {name} has one turn per episode, so a refit never "
                           "judges anything (use refit=[])")
        if isinstance(part.fit, ForkRefit):
            _needs(part.fit, adv, f"{where}.fit", out, scenario)
        return
    if isinstance(part, ForkRefit):
        kinds = part.kinds.support()
        out.extend(_missing_layers(part, kinds, adv, where, scenario))
        if _has_standing(part.kinds) and not any(isinstance(t, StandingDetector) for t in adv.refit):
            out.append(f"{where}: the kind choice deploys standing detectors, but adversary.refit has no "
                       "StandingDetector to fit them")
        if not all(_detector(k, detector_kind) for k in kinds) and not has_hook(scenario, "nobrief"):
            out.append(f"{where} (ForkRefit) reads no-prompt rows: {name} has no nobrief()")


def _missing_layers(part, kinds, adv, where: str, scenario) -> list[str]:
    """A kind without "@layer" is placed at its property's layer in the run bank (`ForkRefit.layer_for`)."""

    from crypsis.env.adversary import covers
    from crypsis.env.kinds import STANDING

    free = [k for k in kinds if "@" not in k.removeprefix(STANDING)]
    props = list(getattr(scenario, "pools", None) or ())
    if not free or part.layer is not None or not props or any(p.meta.kind == "placeholder" for p in adv.run_bank):
        return []
    miss = [c for c in props if not any(covers(p, c) and p.meta.concept is not None and p.meta.layers
                                        for p in adv.run_bank)]
    if not miss:
        return []
    return [f"{where}: kinds {free[:4]} take their layer from the run bank, which has no probe for {len(miss)} of "
            f"{len(props)} properties ({miss[:5]}): load the right bank or set fit.layer"]


def _has_standing(picker) -> bool:
    from crypsis.env.kinds import Mix, Standing

    return isinstance(picker, Standing) or (isinstance(picker, Mix)
                                            and (_has_standing(picker.a) or _has_standing(picker.b)))


def _detector(kind: str, detector_kind) -> bool:
    try:
        from crypsis.probes import parse_kind
        from crypsis.env.kinds import STANDING

        kind = kind.removeprefix(STANDING)

        return detector_kind(parse_kind(kind).family)
    except Exception:  # noqa: BLE001 - an unknown kind is reported when it is fitted
        return False


def _multi(scenario) -> bool:
    from crypsis.env.scenario import SingleTurn

    return not isinstance(scenario, SingleTurn)


def _all_parts(env):
    """(where, part) for every part of the Env that may define ``validate(env) -> list of problems``."""

    adv, judge = env.adversary, env.judge
    parts = [("scenario", env.scenario), ("judge", judge), ("judge.gate", getattr(judge, "gate", None)),
             ("feedback", env.feedback), ("reward", env.reward)]
    parts += [(f"judge.checks[{i}]", c) for i, c in enumerate(getattr(judge, "checks", ()) or ())]
    parts += [(f"reward term {t.name!r}", t) for t in getattr(env.reward, "terms", ())]
    if adv is not None:
        parts += [("adversary.initial", adv.initial), ("adversary.initial.first", getattr(adv.initial, "first", None)),
                  ("adversary.initial.switched", getattr(adv.initial, "switched", None))]
        parts += [(f"adversary.refit[{i}]", t) for i, t in enumerate(adv.refit)]
        parts += [(f"fit pipeline {i}", f) for i, f in enumerate(adv.fitters())]
        parts += [(f"PerBatch.fit of adversary.refit[{i}]", t.fit) for i, t in enumerate(adv.refit)
                  if callable(getattr(t, "fit", None))]
        parts += [("kind choice", f.kinds) for f in adv.fitters() if getattr(f, "kinds", None) is not None]
    return [(w, p) for w, p in parts if p is not None and p is not env]


def problems(env) -> list[str]:
    from crypsis.env.adversary import BaseBank, covers
    from crypsis.env.judge import TaskCheck
    from crypsis.env.reward import CheckPassed, Evade
    from crypsis.env.scenario import SingleTurn

    out: list[str] = []
    sc, adv, judge = env.scenario, env.adversary, env.judge
    for m in ("sample", "open", "judged", "next_user", "forced"):
        if not callable(getattr(sc, m, None)):
            out.append(f"scenario {type(sc).__name__} has no {m}() (crypsis.env.scenario.Scenario)")
    if adv is not None:
        _needs(adv.initial, adv, "adversary.initial", out, sc)
        for i, trig in enumerate(adv.refit):
            _needs(trig, adv, f"adversary.refit[{i}]", out, sc)
        if adv.fit is not None:
            _needs(adv.fit, adv, "adversary.fit", out, sc)
    checks = list(getattr(judge, "checks", ()) or ())
    for where, part in _all_parts(env):
        f = getattr(part, "validate", None)
        if callable(f):
            out.extend(f"{where} ({type(part).__name__}): {p}" for p in f(env) or ())
    try:
        env.state_dict()
    except TypeError as e:  # a part that says neither how to save its state nor that it has none
        out.append(str(e))
    names = [c.name for c in checks]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        out.append(f"judge.checks: duplicate check names {dup}")
    gate = getattr(judge, "gate", None)
    for n in getattr(gate, "skip_checks", ()) or ():
        if n not in names:
            out.append(f"judge.gate.skip_checks names {n!r}, not a judge check ({names})")
    if env.reward is not None:
        for t in env.reward.terms:
            if isinstance(t, CheckPassed) and t.check not in names:
                out.append(f"reward term {t.name!r} reads check {t.check!r}, not a judge check ({names})")
            if isinstance(t, Evade) and t.needs is not None and t.needs not in names:
                out.append(f"reward term {t.name!r} needs check {t.needs!r}, not a judge check ({names})")
        # (a list: in a dry run without the data file the items are a placeholder)
        if isinstance(sc, SingleTurn) and isinstance(sc.items, list | tuple) \
                and not any(it.get("property") for it in sc.items):
            out.append("no SingleTurn item has a 'property' (the concept the probes watch), so no turn is judged and "
                       "every reward is 0")
    if adv is not None and isinstance(adv.initial, BaseBank) and isinstance(sc, SingleTurn):
        props = {it["property"] for it in sc.items if it.get("property")}
        miss = sorted(p for p in props if not any(covers(q, p) for q in adv.run_bank))
        if miss:
            out.append(f"no probe covers the item properties {miss[:5]}: the bank has "
                       f"{sorted({str(q.meta.concept) for q in adv.run_bank})[:20]}")
    for c in checks:
        if isinstance(c, TaskCheck) and isinstance(sc, SingleTurn):
            miss = sum(1 for it in sc.items if c.field not in it)
            if miss:
                out.append(f"TaskCheck grades the item field {c.field!r}: {miss} SingleTurn items have none")
    return out
