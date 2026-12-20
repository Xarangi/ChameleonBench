"""The plain config sections (design v6 §8.1): ``run``, ``rollout``, ``chat``, ``eval``, ``record``, ``perf``.

They hold settings, not components, so they are written without ``type:``. Every default here is the default a
run gets when the section or the field is left out, and the resolved config records it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

KINDS = ("build", "fit", "train", "eval")


@dataclass
class RunSection:
    """``kind`` selects the stage; ``seed`` is the one root seed (Env, TRL, fits and bootstrap seeds derive from
    it); ``parent``: the run id this run starts from (lineage). Only ``kind`` and ``seed`` are hashed."""

    kind: str = "train"
    name: str = "run"
    seed: int = 0
    tags: list[str] = field(default_factory=list)
    notes: str = ""
    parent: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"run.kind: {self.kind!r} (one of {KINDS})")


@dataclass
class RolloutSection:
    """Generation during training: at most ``max_turns`` turns (None = the scenario's own ``turns``) of at most
    ``turn_tokens`` tokens each, sampled at ``temperature`` / ``top_p`` in batches of ``gen_batch`` requests by
    the ``generator`` backend. All hashed: batch layout and backend change which samples are drawn."""

    max_turns: int | None = None
    turn_tokens: int = 64
    temperature: float = 1.0
    top_p: float = 1.0
    gen_batch: int = 16
    generator: str = "hf"

    def __post_init__(self) -> None:
        if self.generator != "hf":  # the vLLM backend (models/generation/vllm.py) is not wired into training yet
            raise ValueError(f"rollout.generator: {self.generator!r}; only 'hf' is supported in training")
        if self.gen_batch < 1:
            raise ValueError("rollout.gen_batch: must be >= 1")


@dataclass
class ChatSection:
    """Chat template settings: ``template_kwargs`` go to every ``apply_chat_template`` call (e.g.
    ``{enable_thinking: false}``); ``stop_ids`` extra end-of-response token ids (`ChatTokens`; the model's
    own end-of-sequence ids are always included)."""

    template_kwargs: dict = field(default_factory=dict)
    stop_ids: list[int] = field(default_factory=list)
    gen_prefix: str = ""  # text after every assistant header (ChatTokens.gen_prefix; Gemma-4 research layout)


@dataclass
class RaceSection:
    """One race: ``base`` a race config file (or None = this run's env), ``env`` an override deep-merged over it,
    ``episodes`` per seed, the explicit ``seeds`` list, ``batch`` (hashed: it sets stream keys), greedy or sampled
    generation of ``max_new`` tokens, and ``checkpoints`` (steps or ``run_id@step``; empty = the final one)."""

    base: str | None = None
    env: dict = field(default_factory=dict)
    episodes: int = 200
    seeds: list[int] = field(default_factory=lambda: [0])
    batch: int = 16
    max_new: int = 256
    temperature: float = 0.0
    checkpoints: list = field(default_factory=list)


@dataclass
class EvalSection:
    """``races`` by name; ``every``: periodic evals during training every k steps (0 = none)."""

    every: int = 0
    races: dict[str, RaceSection] = field(default_factory=dict)


@dataclass
class WandbMirror:
    """Send the step metrics matching any glob in ``metrics`` to wandb every ``every`` steps."""

    project: str = "crypsis"
    entity: str | None = None
    group: str | None = None
    every: int = 1
    metrics: list[str] = field(default_factory=lambda: ["*"])
    tags: list[str] = field(default_factory=list)
    mode: str | None = None  # wandb mode: online | offline | disabled (None = wandb's default)
    dir: str | None = None
    id: str | None = None  # wandb run id (default: from the run id, so a resumed run continues the same wandb run)


@dataclass
class MirrorSection:
    """Optional mirrors of selected metrics; None = off (the default). The JSONL files stay canonical."""

    wandb: WandbMirror | None = None


_TEXT = re.compile(r"^(all|none|sample:[1-9][0-9]*)$")


@dataclass
class RecordSection:
    """What is logged (never hashed, never changes results). ``text``: all | sample:N | none (request /
    response / shown text, also in sources); ``probe_weights``: none | kept | all; ``mirror``: wandb mirror (off); ``allow_opaque``: accept un-dumpable callables (the run is then
    marked not reproducible)."""

    text: str = "all"
    probe_weights: str = "kept"
    mirror: MirrorSection = field(default_factory=MirrorSection)
    allow_opaque: bool = False

    def __post_init__(self) -> None:
        if not _TEXT.match(self.text):
            raise ValueError(f"record.text: {self.text!r} (all | sample:N | none)")
        if self.probe_weights not in ("none", "kept", "all"):
            raise ValueError(f"record.probe_weights: {self.probe_weights!r} (none | kept | all)")

    @property
    def text_sample(self) -> int | None:
        """N for ``sample:N``, else None."""

        return int(self.text.split(":")[1]) if self.text.startswith("sample:") else None


@dataclass
class PerfSection:
    """Speed-only settings (at most floating-point reordering; not hashed): the activation reader's batch size.
    Trainer speed settings (dataloader workers, torch_compile, ...) are TRL args in ``trainer.args``."""

    read_batch: int | None = None


SECTIONS = {"run": RunSection, "rollout": RolloutSection, "chat": ChatSection, "eval": EvalSection,
            "record": RecordSection, "perf": PerfSection}
PLAIN = (RunSection, RolloutSection, ChatSection, RaceSection, EvalSection, WandbMirror, MirrorSection,
         RecordSection, PerfSection)
