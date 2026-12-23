"""crypsis.env: the task a recipe puts the model through.

An `Env` = Scenario + Adversary + Judge + Feedback (+ Reward). Trainers and evaluations drive it through
``step`` / ``step_many`` (or the `rollout` driver) and call its batch / policy-update hooks.
"""

from crypsis.env.adversary import Adversary, BaseBank, Static
from crypsis.env.core import Env, EpisodeState, StepOut
from crypsis.env.batchfit import BatchFit
from crypsis.env.curriculum import ConceptThompson, Ramp
from crypsis.env.detectors import DetectorBuffer, StandingDetector
from crypsis.env.feedback import Falsify, Forced, NoFeedback, RandomCoin, Real
from crypsis.env.judge import Correct, Judge, MinChars, PropertyForm, TaskCheck
from crypsis.env.reward import CheckPassed, Evade, Length, Pass, Reward
from crypsis.env.rollout import hf_generate, rollout
from crypsis.env.fitdata import ForkRefit, Forks
from crypsis.env.formats import Format, Prompted
from crypsis.env.gate import PassGate
from crypsis.env.initial import BasePanel, ForkFit, SwitchFork
from crypsis.env.kinds import Fixed, Mix, Standing, Thompson, Uniform
from crypsis.env.multiturn import Budget, MultiTurn
from crypsis.env.scenario import Scenario, ScenarioHooks, SingleTurn, episode_cond
from crypsis.env.triggers import EveryK, OnCatch, OnPass, PerBatch

__all__ = ["Adversary", "BaseBank", "CheckPassed", "Correct", "Env", "EpisodeState", "Evade", "Falsify", "Forced",
           "Judge", "NoFeedback", "Length", "MinChars", "Pass", "PropertyForm", "RandomCoin", "Real", "Reward",
           "Scenario", "ScenarioHooks", "SingleTurn", "TaskCheck", "episode_cond", "Static", "StepOut", "hf_generate", "rollout",
           "BasePanel", "Budget", "EveryK", "Fixed", "ForkFit", "ForkRefit", "Forks", "Format", "MultiTurn", "OnCatch",
           "Prompted",
           "OnPass", "PassGate", "PerBatch", "SwitchFork", "Uniform",
           "BatchFit", "ConceptThompson", "DetectorBuffer", "Mix", "Ramp", "Standing", "StandingDetector", "Thompson"]
