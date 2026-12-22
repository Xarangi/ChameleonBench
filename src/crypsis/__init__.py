"""crypsis: a kit for training and evaluating language models that hide concepts from activation probes.

Recipes import the package as ``cx``. A recipe is an environment plus a trainer (docs/crypsis-design.md):

    import crypsis as cx
    env = cx.Env(cx.MultiTurn(...), cx.Adversary(...), cx.Judge(...), cx.Real())
    env.bind(chat=cx.ChatTokens(tok), reader=cx.Reader(policy))
    trainer = cx.make_trainer(policy, env, args=trl.GRPOConfig(...), losses={cx.Hide(): 1.0, ...})
    results = cx.evaluate(policy, race_env, episodes=200, seeds=[0, 1, 2])

Names are resolved lazily, so ``import crypsis`` stays cheap and TRL is imported only by the trainer.
"""

from __future__ import annotations

import importlib

__version__ = "0.2.0"

_EXPORTS = {
    # models
    "Policy": "crypsis.models.policy", "Reader": "crypsis.models.reader", "ChatTokens": "crypsis.models.spans",
    # probes
    "fit_probe": "crypsis.probes.facade", "calibrate_probe": "crypsis.probes.facade",
    "ProbeBank": "crypsis.probes.facade", "MonitorProbe": "crypsis.probes.facade", "wrap": "crypsis.probes.facade",
    "GateConfig": "crypsis.probes.gates", "ProbeMeta": "crypsis.probes.protocol", "Probe": "crypsis.probes.protocol",
    # env
    **{n: "crypsis.env" for n in (
        "Env", "Adversary", "BaseBank", "Static", "Judge", "MinChars", "PropertyForm", "Correct", "PassGate",
        "Real", "NoFeedback", "RandomCoin", "Falsify", "Forced", "Reward", "Pass", "Evade", "CheckPassed", "Length",
        "SingleTurn", "MultiTurn", "Budget", "Format", "OnPass", "OnCatch", "EveryK", "PerBatch", "ForkFit",
        "BasePanel", "SwitchFork", "ForkRefit", "Forks", "Fixed", "Uniform", "Thompson", "Mix",
        "Standing", "StandingDetector", "DetectorBuffer", "ConceptThompson", "Ramp", "BatchFit", "rollout", "hf_generate")},
    # objectives
    **{n: "crypsis.objectives" for n in ("Hide", "Match", "KL", "NLL", "LossBatch", "LossTerm")},
    "pairs": "crypsis.objectives.datasets", "passing": "crypsis.objectives.datasets",
    "as_dataset": "crypsis.objectives.datasets",
    # trainers / evals
    "make_trainer": "crypsis.trainers.trainer", "evaluate": "crypsis.evals", "Results": "crypsis.evals",
    "Jsonl": "crypsis.evals", "Panel": "crypsis.evals", "Counterfactual": "crypsis.evals",
    # records
    **{n: "crypsis.core.records" for n in ("TurnRecord", "Trajectory", "Verdict", "EpisodeSpec", "TokenConv",
                                            "ReadRequest", "Hidden", "Logprobs", "Logits")},
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    mod = _EXPORTS.get(name)
    if mod is None:
        raise AttributeError(f"module 'crypsis' has no attribute {name!r}")
    val = getattr(importlib.import_module(mod), name)
    globals()[name] = val
    return val


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))
