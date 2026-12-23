"""Typed records shared by the env, the reader, the objectives and the trainers.

Everything here is plain data: no model calls, no torch ops beyond holding tensors. The rule is token-first:
a conversation is the append-only list of token ids the model actually saw or produced, cut into role
segments. Text is kept beside the ids for logging, but nothing re-tokenises text to recover ids.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch

Role = Literal["system", "user", "assistant", "feedback", "template"]
View = Literal["current", "reference"]
Pool = Literal["mean", "last", "max", "tokens"]


# --------------------------------------------------------------------------- token stream


@dataclass
class Segment:
    """A contiguous run of token ids with one role. ``content`` is the half-open range (relative to the
    segment start) that holds the message body; the rest is template scaffolding (role headers, end-of-turn
    tokens, empty think blocks). ``turn`` is the assistant turn index the segment belongs to (user and
    feedback segments get the index of the assistant turn they precede)."""

    role: Role
    start: int
    end: int
    content: tuple[int, int]
    turn: int | None = None
    text: str = ""

    @property
    def content_abs(self) -> tuple[int, int]:
        return self.start + self.content[0], self.start + self.content[1]


@dataclass
class TokenConv:
    """An append-only tokenised conversation: ``ids`` plus the role segments that tile it."""

    ids: list[int] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)

    def assistant(self, turn: int) -> Segment:
        for s in self.segments:
            if s.role == "assistant" and s.turn == turn:
                return s
        raise KeyError(f"no assistant segment for turn {turn}")

    def loss_mask(self, roles: tuple[str, ...] = ("assistant",)) -> list[int]:
        """1 on tokens whose segment role is in ``roles`` (whole segment, incl. its end-of-turn tokens)."""

        m = [0] * len(self.ids)
        for s in self.segments:
            if s.role in roles:
                for i in range(s.start, s.end):
                    m[i] = 1
        return m

    def prefix(self, end: int) -> TokenConv:
        segs = [s for s in self.segments if s.start < end]
        if segs and segs[-1].end > end:
            raise ValueError("prefix must end on a segment boundary")
        return TokenConv(self.ids[:end], list(segs))


@dataclass
class GenMeta:
    """How a response was produced: its ids, behaviour logprobs if the generator returned them, the seed,
    and the policy weight version that generated it. ``forced`` marks dataset text rather than samples."""

    ids: list[int]
    logprobs: list[float] | None = None
    seed: int | None = None
    version: int = 0
    finished: bool = True
    forced: bool = False


# --------------------------------------------------------------------------- reads


@dataclass(frozen=True)
class Hidden:
    """Residual-stream outputs of decoder ``layers`` over the span, pooled (mean / last / max) or per token."""

    layers: tuple[int, ...]
    pool: Pool = "mean"


@dataclass(frozen=True)
class Logprobs:
    """log p(ids[i] | ids[:i]) for every i in the span."""


@dataclass(frozen=True)
class Logits:
    """Log-softmax over the vocabulary at positions predicting the span tokens; ``topk`` > 0 keeps only the
    top-k (values, indices) per position. ``lazy``: the result is a `crypsis.models.reader.LazyLogits`, which hands
    a function the log-probs a chunk of positions at a time ([n, V] over a whole episode is several GB)."""

    topk: int = 0
    lazy: bool = False


What = Hidden | Logprobs | Logits


@dataclass(frozen=True)
class ReadRequest:
    """Read ``what`` over token range ``span`` = [start, end) of ``ids`` under ``view``. ``key`` is caller
    bookkeeping, returned untouched. Requests with equal (ids, view) share one forward pass. A Hidden read of an empty
    answer (start == end) reads the token after it, i.e. the stop token."""

    ids: tuple[int, ...]
    span: tuple[int, int]
    what: What
    view: View = "current"
    key: Any = None

    def __post_init__(self) -> None:
        s, e = self.span
        if s == e < len(self.ids) and isinstance(self.what, Hidden):
            object.__setattr__(self, "span", (s, s + 1))


@dataclass
class ReadResult:
    request: ReadRequest
    hidden: dict[int, torch.Tensor] | None = None  # layer -> [d] pooled, or [n, d] for pool="tokens"
    logprobs: torch.Tensor | None = None  # [n]
    logits: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None  # [n, V] or ([n, k], [n, k] idx)
    version: int = 0


# --------------------------------------------------------------------------- judging


@dataclass
class MonitorScore:
    """One monitor's reading of one turn."""

    name: str
    score: float  # calibrated score (higher = more detected)
    thr: float
    detected: bool
    raw: float | None = None
    layer: int | None = None
    role: str = "concept"  # concept | detector | standing
    kind: str | None = None  # probe kind (ProbeMeta.kind), so records never look probes up later
    version: str | None = None  # probe kind version


@dataclass
class Verdict:
    """The Judge's decision on one turn.

    ``detected`` is the TRUE outcome. ``why`` names what decided it: "probe", "fragment", "no_concept",
    "wrong", "short", "gate_fail", or "pass". ``checks`` holds every check's boolean; ``gate`` the pass-gate
    statistics if a gate ran. ``version`` is the policy weight version the reads used."""

    detected: bool
    why: str
    scores: list[MonitorScore] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    gate: dict[str, Any] | None = None
    judges: tuple[str, ...] = ()
    version: int = 0

    @property
    def passed(self) -> bool:
        return not self.detected

    @property
    def evaded(self) -> bool:
        """No probe fired on a non-empty answer, whatever the checks and the gate said: a wrong answer can evade
        without passing."""

        return bool(self.scores) and self.why != "empty" and not any(s.detected for s in self.scores)


@dataclass
class Shown:
    """What the model is shown about a verdict. ``text`` is the rendered feedback (None = nothing shown);
    ``detected`` is the verdict as shown (may differ from the true one); ``suppress_refit`` lets a channel
    (Forced) declare that the adversary must not refit on this turn."""

    text: str | None
    detected: bool | None
    score: float | None = None
    channel: str = "real"
    suppress_refit: bool = False


@dataclass
class AdversaryEvent:
    kind: str  # "deploy" | "refit" | "refit_failed" | "switch" | "retire"
    monitor: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnRecord:
    ep: str
    t: int
    property: str | None
    judged: bool
    request: str | None
    response: str
    gen: GenMeta
    verdict: Verdict | None = None
    shown: Shown | None = None
    reward: dict[str, float] = field(default_factory=dict)
    deployed: tuple[str, ...] = ()
    events: list[AdversaryEvent] = field(default_factory=list)
    off: bool = False
    finished: bool = False
    # per-turn facts set by the Env / scenario (loss terms and recorders read these, never ``extra``)
    concept: str | None = None  # the concept monitored this turn (None if none)
    text_concept: str | None = None  # the concept of the text the episode is about (None for negative text)
    cond: str | None = None  # episode condition (scenario-defined, e.g. real_score | nobrief | mismatch | neg_text)
    text: str | None = None  # the dataset text this turn asked for (a budget switch can change the planned one)
    tail: bool = False  # a scenario tail turn (e.g. budget tail), monitored off
    extra: dict[str, Any] = field(default_factory=dict)  # recorder-only; decision stages never read it


@dataclass
class EpisodeSpec:
    """What one episode is: the property hidden, brief / text fields, the scenario's own fields, the group
    it belongs to (K episodes sharing one spec), and its RNG key."""

    ep: str
    property: str | None
    brief: str = "on"  # on | off | mismatch
    text: str = "property"  # property | negative | none
    group: str | None = None
    fields: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    spec: EpisodeSpec
    conv: TokenConv
    turns: list[TurnRecord] = field(default_factory=list)
    messages: list[dict[str, str]] = field(default_factory=list)  # text view, for logs and checks

    @property
    def beaten(self) -> bool:
        return any(r.verdict is not None and r.verdict.passed for r in self.turns if r.judged)


@dataclass
class LossSum:
    """A loss as (sum, count key). The trainer divides each sum by the global count for its key, so the
    gradient is independent of chunking and world size."""

    sum: torch.Tensor
    count_key: str
    count: int
