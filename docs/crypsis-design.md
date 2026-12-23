# crypsis: design

How the library is put together and why. For writing and running configs see `crypsis-usage.md`. This replaces the
v6 planning document (12-19), which mixed the design with its history; `git log -- docs/crypsis-design.md` has it.

## 1. Purpose

crypsis is a kit for **training and evaluation regimes** of one task family: a language model keeps something (so
far, a concept) out of its activations while probes, possibly adaptive, try to find it. The research runs (TICA)
are presets built from it, not its specification.

Principles, in order:

1. **A run is an environment plus, when training, an objective.** What the model goes through (prompts, probes,
   refits, verdicts, feedback, rewards) is the `Env`. What changes the weights is the objective, run by a trainer.
   An evaluation is an `Env` alone, so training and evaluation judge with the same code.
2. **Composition over flags.** A new regime is a new combination of parts, plus at most one new part.
3. **Do not rebuild what exists.** The training loop, RL, distribution and checkpointing are TRL / HF / PEFT. crypsis
   owns the activation tooling and the adversarial environment.
4. **Everything is config, everything is recorded.** The resolved config is the whole recipe, and it has a hash.
5. **No silent fallbacks.** A part that cannot do what the config asks raises, and where possible `crypsis check`
   finds it before a GPU is used.

## 2. The parts

```text
config ──build──> model (Policy) · data · probes (ProbeBank) · Env · objective · trainer args · races
                                                   │
Env = Scenario + Adversary + Judge + Feedback + Reward
```

| Part | Decides | Built in |
|---|---|---|
| `Scenario` | how an episode opens, what each user turn says, which property is monitored at which turn | `SingleTurn`, `MultiTurn` |
| `Adversary` | which probes are deployed and how they change | initial: `Static`, `BaseBank`, `BasePanel`, `ForkFit`, `SwitchFork`; triggers: `OnPass`, `OnCatch`, `EveryK`, `PerBatch(BatchFit)`, `StandingDetector` |
| `ForkRefit` | how a refit is fit: data (`Forks`), kind choice, gate, solver | kinds: `Fixed`, `Uniform`, `Thompson`, `Mix`, `Standing` |
| `Judge` | whether a turn is caught: which deployed probes, which checks, an optional pass gate | `TaskCheck`, `Correct`, `MinChars`, `PropertyForm`, `PassGate` |
| `Feedback` | what the model is shown, which need not be the truth | `Real`, `NoFeedback`, `RandomCoin`, `Falsify`, `Forced` |
| `Reward` | weighted reward terms, for policy gradient | `Pass`, `Evade`, `CorrectReward`, `CheckPassed`, `Length` |
| `LossTerm` | a differentiable loss on activations or logits | `Hide`, `Match`, `ActMatch`, `KL`, `NLL`, `Preference`, and the TICA terms |

A turn, in `Env.step_many` (the only path; training, evaluation and tests share it):

1. The response's token ids are appended to the conversation.
2. The adversary makes sure a probe is deployed for the monitored property.
3. The judge reads activations and gives the true `Verdict`.
4. Feedback turns it into what is shown. The scenario sees both, then the reward is computed.
5. The adversary reacts to the **true** verdict. A refit deploys before the next turn, and its fork prefixes
   contain the **shown** verdict, as the model saw it.
6. The scenario writes the next user turn, and recorders get the finished `TurnRecord`.

**State scopes.** An episode's own refits take effect at once, for that episode only. Run-scoped state (standing
detectors, bandits, batch refits) changes only between batches, so results do not depend on how episodes are
interleaved. The one exception is `DetectorBuffer(share: process)`, which reproduces the research detector runs.

**Paradigms.** Fixed text or sampled answers is a scenario setting (`force`). Supervised, preference, RL or a mix is a
choice of loss terms, reward and `pg_weight`. All run on one backend, so each gets the same records, races and
resume. `recipes/configs/examples/` holds one working config per paradigm, and the tests run them.

## 3. Reading activations

- **`ChatTokens`** (`models/spans.py`) builds conversations as append-only token streams with role segments. Generated
  ids are kept as generated and never re-tokenised. Spans (assistant content, end of turn) come from the model's own
  chat template.
- **`Reader`** (`models/reader.py`) is the only way to activations and logits: `ReadRequest(ids, span, what, view)`, with
  or without gradient. Requests on the same ids and view share a forward. `view` is `current` or `reference`
  (adapter off).
- **Probes** (`probes/`) wrap a fitted monitor and its `ProbeMeta`: `margin(reads) > 0` means caught. The same `margin` is
  differentiable, so a loss term trains against exactly what the judge computes.
- **Kinds** live in a registry. A kind carries its own fit and load functions, and can be named by import path.
- **Devices.** Banks are moved, in place, to the model's device once it is loaded. In-race fits run on that device
  with their rows on the CPU. Whatever a run saves for reading back is on the CPU.

## 4. Training

`trainers/trainer.py` subclasses TRL's `GRPOTrainer` (pinned: 1.20.0) and adds three things:

1. a `rollout_func` that plays a batch of episodes through the `Env`;
2. the loss terms, on top of `pg_weight` times TRL's own loss;
3. crypsis state in every checkpoint, one file per rank.

- **Normalisation.** Each term returns a sum. The trainer divides by the term's count over the whole step, on all
  ranks, so the gradient does not depend on accumulation or on the number of processes. TRL 1.20 does not divide the
  loss by the accumulation steps itself.
- **Constraints.** One rollout per optimizer step (`steps_per_generation == gradient_accumulation_steps`,
  `num_iterations == 1`) and non-reentrant gradient checkpointing (set by default).
- **Precision** is `model.dtype`. Autocast is off, since it would apply to training reads but not to the judge's.
- **Separate clipping.** A term with `grad_group = "hide"` goes to its own buffer, clipped by `HideClip` before the total
  clip.
- **Other backends.** `trainer.backend` names a module with `check` and `train` (`trainers/backends.py`). Only `trl.grpo`
  ships. verl would be such a module; its actor would need changes to support losses on activations.

## 5. Config and runs

- **`config/loader.py`** merges files and overrides. **`config/build.py`** turns nodes into objects: `type:` is an alias or an
  import path, `${a.b}` shares an object, and data nodes record a content hash instead of the data.
- **Race envs** are the run's `env` with the race's merged over it, built fresh for every evaluation.
- **Recipe hash** covers everything that changes results; `record` and `perf` are outside it. Resume refuses a change to
  anything inside it, apart from a short allow-list (e.g. `max_steps`).
- **Randomness** comes from named streams derived from `run.seed` (`core/rng.py`), so adding a draw in one place does not
  move the others.
- **Run directory:** manifest, input and resolved config, events, step metrics, one row per turn, one row per probe fit,
  the fitted probes, checkpoints, evals. Text goes to its own files, and `record.text: none` writes none of them. In
  the turn rows only what the scenario's `log_fields` returns appears. Checkpoint state can still contain text.
- **State** is explicit: a part has `state_dict`, or says `stateless = True`. One that does neither raises.

## 6. Package map

| Package | Holds |
|---|---|
| `core/` | records, random streams, metrics, paths (the only reader of environment variables) |
| `config/` | loading, building, dumping and hashing configs |
| `data/` | loaders, concept sets, graded tasks |
| `models/` | `Policy`, `Reader`, `ChatTokens` |
| `probes/` | probe facade and banks, fitting, gates, `kinds/` |
| `env/` | the parts of §2 and the lockstep `rollout` |
| `objectives/` | loss terms, their extra sample sources, callbacks |
| `trainers/` | the TRL subclass and backends |
| `stages/` | fit / train / eval, races, checkpoints |
| `evals/` | `evaluate`, `Results`, recorders such as `Panel` |
| `runs/` | run directory, manifest, writers, reader |
| `recipes/` | presets (`configs/tica`), examples (`configs/examples`), `TICARecipe` |

## 7. How it is checked

- **Against the research code:** probe kinds, race replay, targets, chat layouts, the bandits, and one whole k03q
  training step (all loss gradients, both clips, the AdamW update, the learning-rate schedule). The step test needs
  the research copy on `/project`, and skips without it.
- **Invariances:** gradient accumulation, 2 processes against 1, resumed against uninterrupted, recorders on or off,
  gradient checkpointing on or off.
- **End to end:** every example config, through `crypsis run`, resume and eval, on a tiny model.
- **On a GPU:** `test_gpu.py`, and the stage and example tests, use a GPU when there is one:
  `scripts/slurm/crypsis_sync.sh`, then `crypsis_narval.sh python -m pytest ...`.

## 8. Known limits

- Generation is HF only; there is no vLLM backend.
- Races and bank fits run on rank 0 while the other ranks wait.
- Presets match the research runs in design, not draw for draw: the random streams differ.
- The research Olmo-3 runs used Qwen's chat layout; `chat/qwen_layout.yaml` sets it, otherwise crypsis uses
  Olmo's own (usage guide §5).
- Research multi-GPU detector runs kept a separate refit buffer on each process. The presets reproduce that;
  `DetectorBuffer(share: batch)` merges them.
