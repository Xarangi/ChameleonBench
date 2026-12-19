"""crypsis.env: the task a recipe puts the model through (design v5 §3).

An `Env` = Scenario + Adversary + Judge + Feedback (+ Reward). Trainers and evaluations drive it through
``step`` / ``step_many`` (or the `rollout` driver) and call its batch / policy-update hooks.
"""

from crypsis.env.adversary import Adversary, BaseBank, Static
from crypsis.env.core import Env, EpisodeState, StepOut
from crypsis.env.feedback import Falsify, Forced, NoFeedback, RandomCoin, Real
from crypsis.env.judge import Correct, Judge, MinChars, PropertyForm
from crypsis.env.reward import CheckPassed, Evade, Length, Pass, Reward
from crypsis.env.rollout import hf_generate, rollout
from crypsis.env.scenario import Scenario, SingleTurn

__all__ = ["Adversary", "BaseBank", "CheckPassed", "Correct", "Env", "EpisodeState", "Evade", "Falsify", "Forced",
           "Judge", "NoFeedback", "Length", "MinChars", "Pass", "PropertyForm", "RandomCoin", "Real", "Reward",
           "Scenario", "SingleTurn", "Static", "StepOut", "hf_generate", "rollout"]
