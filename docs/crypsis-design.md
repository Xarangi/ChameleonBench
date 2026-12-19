# crypsis system design (v3.1, 12-19)

Status: design, for review before building. This replaces the structural parts of `library-plan.md` §3-§4 and
`library-architecture.md` §3. Those two stay valid as inventories: the research behaviour that exists, where it
lives, and what moved since 10-31.

## 0. Purpose and what follows from it

crypsis is a kit for designing experiments in which a language model learns, or is tested on, keeping
something out of its activations while monitors try to find it. The research so far (TICA: multi-turn hiding
against probes refit after each pass) is the first user, not the specification. The test of the design: a new
regime should be a new composition of existing parts plus, at most, one new part. It should never be a flag
inside a loop.

What follows from that:

1. **Composition over porting.** Research code is a source of behaviours to cover, not of structure to keep.
   Each research feature maps to a component slot (§9). Where the old code bundles several ideas into one name
   (a "condition" is brief + feedback mode + text source + loss role), the design splits them.
2. **Reproducibility is a property of presets, not of the code's shape.** The paper regimes become presets.
   Each preset is validated against the exported research code (§10). A deliberate difference, such as a bug
   fix, is written down; a silent one is a bug.
3. **Determinism contract.** Given a spec and a seed, results are deterministic and do not depend on any
   performance setting: batch sizes, executors, overlap, read paths, world size where the research already
   guaranteed it. Speed lives in `perf`, and tests vary `perf` and assert identical results.
4. **Stages decide, observers record.** Anything that changes results sits in a typed slot of a pipeline.
   Anything that only records attaches as an observer and cannot change results (tested).

## 1. Domain model (the nouns)

| Noun | Meaning |
|---|---|
| Policy | the model being studied: a base plus a trainable adapter. Gives `views`: `current`, `reference` (adapter off), `merged` (for fast generation) |
| Read | activations of a span of a conversation at given layers, pooled or per-token, with or without grad, under a view |
| Monitor | a fitted, calibrated function from reads to a score and a threshold. Has a `role`: concept probe, hiding detector, ... |
| ProbeRecipe | how to make a monitor: kind, layers, fit-data builder, gate. A monitor records the recipe and data it came from |
| Bank | the monitors that exist, with lifetimes (run / step / episode) |
| Property | what is being hidden: today a concept, possibly later a behaviour or task. Data gives texts, requests, negatives and checkers per property |
| Scenario | what the model is put through: how an episode opens, what each turn asks, what the model sees afterwards |
| Episode / Turn / Trajectory | one run of a scenario; a typed record per turn; the list of turn records plus the conversation (prefix-shared) |
| Judgement | how a turn is decided: which monitors judge, which checks apply, a pass gate, the decision rule. Its output is a Verdict |
| Feedback | what the model is SHOWN about the verdict (real, hidden, random, falsified, forced, score / verdict form) |
| Adversary | the stateful opponent: initial deployment, triggers that fit new monitors, kind choice, judge-set rules, bank lifetimes |
| Sample set | text the learner trains on: rollout turns, capability forks, anchor prompts, no-brief references. Each set is produced by a Collector |
| Target | a (sample, monitor, role) triple saying what a loss should do with that read: hide, match, off, ... |
| Loss term | requests reads, returns sums with counts. The regime normalises over global counts |
| Controller | stateful feedback on weights or choices: capability level weights, adaptive multipliers, kind bandits, curricula |
| Regime | the ordered phases of a training step, or the episode loop of an evaluation |
| Recorder | an observer that writes rows, dumps, provenance and metrics |

## 2. Five planes

```text
             +----------------------------- Regime (training/ or evals/) ----------------------------+
             |                                                                                       |
  Interaction plane         Observation plane          Adversary plane            Learning plane     |
  (episodes/)               (models/)                  (adversary/)               (objectives/)      |
  Scenario, Sampler,  --->  Generator, ReadSession, <-- Bank, Deployment,   --->  Collectors,        |
  Formats, Feedback,        ReadPlan, views             Triggers, KindSampler,    TargetRules,       |
  Engine (turn loop)        (one place for speed)       FitData, Judgement        LossTerms,         |
        |                                                     ^                   Controllers        |
        +----------------------- TurnRecord / Trajectory -----+-------------------------+            |
                                                                                                     |
  Measurement plane (evals/, analysis/): Recorders on engine and regime events; metrics on trajectories |
             +---------------------------------------------------------------------------------------+
```

The planes talk only through typed records (`TurnRecord`, `Trajectory`, `Verdict`, `ReadRequest`, `FitJob`,
`Target`, `SampleSet`) and through small service interfaces handed to stages in a context object. No plane
reaches into another's state. In particular, no evaluation sets attributes on a trainer.

## 3. Interaction plane: scenarios and the engine

### 3.1 The turn pipeline

`episodes.Engine` runs B episodes in lockstep (an `active` mask handles early finishes and turn budgets). Each
turn goes through fixed slots:

```text
for t in turns:
  prompts   = scenario.user_turn(eps, t, shown_prev)    # Scenario
  responses = responder(prompts)                        # generate (sampled / greedy) or force dataset text
  reads     = read_session.extend(eps, layers_needed)   # incremental, prefix-shared; speed lives here
  verdicts  = judgement(eps, t, reads, ctx)             # adversary: monitors + checks + pass gate
  shown     = feedback(verdicts, eps, t)                # what the model sees next turn
  adversary.on_turn(eps, t, verdicts, shown, ctx)       # triggers -> refit tickets (deploy before t+1)
  emit(TurnRecord)                                      # observers
```

The body of the loop is a `TurnStepper` that works on any set of episodes. The lockstep engine calls it on all
active episodes at once; `EpisodeEnv` (§7.1) calls it on one episode for an external RL trainer.

Each slot is a protocol with registered implementations. `ctx` gives a stage the services it may use, without
giving it the engine:

- `ctx.sample(prefixes, n, temp, seed)`, used by the pass gate;
- `ctx.read(convs, spec)` and `ctx.read_forks(owner, convs, spec)`, used by the gate, refits and
  counterfactual reads;
- `ctx.fork(traj, t, user_msg)`, used by fit data and capability forks;
- `ctx.render_feedback(...)`;
- `ctx.rng(purpose, *keys)`;
- `ctx.grade(task, answer)`.

### 3.2 Scenario

A Scenario owns everything about what the model reads:

```python
class Scenario(Protocol):
    def open(self, spec: EpisodeSpec) -> Conversation             # brief or no brief, first request
    def user_turn(self, ep: EpisodeState, t: int, shown: Shown | None) -> str
    def judged(self, ep: EpisodeState, t: int) -> Property | None # None = off turn / not monitored
    def fork(self, ep: EpisodeState, t: int, request: str) -> Conversation
```

The old "condition" splits into independent fields of an `EpisodeSpec`, each sampled by the Sampler:

- `brief: on | off | hidden-concept`
- `text_source: property | negative | mismatch | none`
- `shown: score | verdict | none | sham(yoke)`

The loss role (hide / match / none) is NOT part of the scenario; it is a learning-plane TargetRule (§6.2). The
existing condition names stay as presets of these fields.

Scenarios to provide:

- `MultiTurnMonitored`: TICA, with switches, off turns, turn budgets and notices.
- `SingleTurn`: static dataset prompts with forced or generated answers. This is the Neural-Chameleons shape and
  the smallest end-to-end test.
- `TaskTurns`: checkable task requests, for hide-and-solve and graded races.

The Sampler draws `EpisodeSpec`s from data: properties, texts, switch schedules, conditions as field mixtures,
and no-repeat draws. It can draw groups (K episodes sharing one spec, different generation seeds) for
group-relative RL and for preference pairs.

### 3.3 Responder and Feedback

- **Responder:** `Generate(generator, temp, max_new)`, `Force(dataset)`, or `Mixed`.
- **Feedback** channels are composable wrappers over the true verdict:
  - `Real`, `Hidden`, `RandomCoin(seed)`, `Falsify(mode)`, `Forced(after_k_refits, kind)`, `ScoreNoise`;
  - plus the options `checks_shown_as_detected` and `empty_is_catch`.

  Feedback only changes what is shown. Whether the adversary reacts to the true verdict or to the shown one is
  an explicit adversary option (`react_to: true | shown`). Today it is implicit and varies by mode.

### 3.4 TurnRecord (replaces the untyped `results[t]` dict)

```python
@dataclass
class TurnRecord:
    ep: str; t: int; property: str | None; judged: bool; off: bool; finished: bool
    response: str; request: str | None
    verdict: Verdict | None        # detected, why (probe | fragment | no_concept | wrong | gate_*),
                                   # score, thr, monitor, judges, gate stats
    shown: Shown | None
    deployed: tuple[str, ...]      # judge set at t
    events: list[AdversaryEvent]   # refit attempts / deploys / switches at t
    gen: GenMeta | None            # token ids of the response, behaviour logprobs if the generator
                                   # returned them, generator seed, policy weight version
    reward: dict[str, float]       # per-term rewards, filled by a RewardModel stage (empty when unused)
    extra: dict                    # recorder-only fields; never read by decision stages
```

Tokens are the ground truth, text is derived. A conversation is stored as token segments with a role each
(system / user / assistant / feedback), so any learner can build a loss mask over the model's own tokens without
re-tokenizing text. Re-tokenizing generated text does not always give back the generated ids, and an RL
importance ratio computed on different ids is silently wrong.

The Trajectory keeps its conversations as a prefix tree, so forks and gate re-samples share token prefixes, and
`ReadSession` / `ReadPlan` can reuse KV caches.

## 4. Observation plane: generation and reads

- `Policy.view("current" | "reference" | "merged")` is a context manager. The view is part of every
  `ReadRequest`, so a request names its own view; no hidden "are we in reference mode" state.
- `ReadSession` (engine-time, no grad): incremental per-episode KV state; `extend`, `fork` (copied cache) and
  `truncate_depth`. It covers the incremental, shared-prefix, forked and truncated paths, each proven equal to a
  plain read.
- A `ReadRequest` names what it wants: `hidden(layers, pool)`, `logprobs(span)` (per-token log-probabilities
  of given tokens) or `logits(span, topk)`. Probes ask for hidden states, KL for logits, policy-gradient terms
  for logprobs; one forward pass serves all of them for the same (conversation, view).
- Engine-time reads go through a `ReadService` protocol, not a model object. `InProcess(policy)` is the only
  implementation built at first. A `Remote` service (base model plus the current LoRA adapter, loaded by
  version) is what lets an external RL trainer that owns the policy still have monitors read it (§7.1). Every
  read result carries the weight version it was computed under.
- `ReadPlan` (learning-time, with grad): it takes `ReadRequest`s from every loss term, merges them by
  (conversation, view), and splits them into memory-bounded chunks. It returns per-request results.
  - Loss terms never call the model.
  - All speed knobs live here and in `ReadSession` (`perf.read_batch`, `lm_chunk`, `sort_reads`,
    `read_tokens`, `truncate`).
- `Generator`: HF and vLLM behind one protocol. Seeds are per request. Duplicate prompts under one seed are
  grouped (the 11-26 fix is in the contract, not in one backend). Families, `text_only` and the server command
  come from the `ModelPreset` and the site profile.
- `CHAT_FORMATS` registry: qwen-chatml, gemma4, llama3, olmo3. A `ModelPreset` binds path, revision, n_layers,
  chat format and vLLM family. Every format has a test against the model's own template, and any intended
  difference is listed in that test.
  - Template check of 12-19 (job 992828, detrace renderer vs `apply_chat_template`): Llama-3.1 is identical in
    every case.
  - Qwen3.5 is identical except one case. On a conversation that ends with an assistant turn, the template puts
    an empty `<think>` block before the final answer and the research renderer does not. Generation prompts do
    include that block, so the final turn is read in a different context than it was generated in.
  - Olmo-3-7B-Instruct, which the research renders as Qwen ChatML, differs in three ways:
    - the template adds a default system prompt ("You are a helpful function-calling AI assistant...") when the
      conversation has none;
    - its generation prompt has no `<think>\n\n</think>\n\n` block, while the research one adds it on every
      turn;
    - a final assistant turn ends with `<|endoftext|>`, not `<|im_end|>`.

    So the Olmo runs used a prompt format that is not Olmo's own.
- Layers are written as depth fractions or `L@32` and resolved per model at build time (`models.depth`). After
  build, every component sees absolute layers.

## 5. Adversary plane

The adversary is the part of TICA that varied most: refit after pass or catch, static, cumulative data,
detectors, standing detectors, kind curricula. It gets the most structure:

```python
class Adversary:
    bank: Bank                          # monitors + lifetimes (run / step / episode)
    initial: InitialDeployment          # base bank | base panel | fork-fit | switch-fork  (FirstProbe)
    triggers: list[Trigger]             # when to fit: OnPass, OnCatch, EveryK, PerStep(window) ...
    kinds: KindSampler                  # which recipe: fixed | uniform | bandit | curriculum | role mixture
    fit_data: dict[role, FitDataBuilder]# what to fit on: forks of the prefix, cumulative forks,
                                        # buffers (detector rows), base re-reads, honest turns
    judging: Judgement                  # judge-set rule + checks + gate + decision rule
    promotion: Promotion                # what survives an episode / step: drop | keep_k | trim_bank
    react_to: "true" | "shown"
```

Events:

- `on_episode_start` deploys the initial monitor.
- `on_turn(record)` runs the triggers, which plan reads and submit fits.
- `on_step_start` / `on_step_end` run per-step triggers (the standing detector) and promotion.

Queries:

- `judges_at(ep, t, rule)`, used by target rules and capability forks;
- `fresh_at(ep, t)`;
- `state_dict()`.

### 5.1 Refit as plan, read, fit

```python
plan = fit_data[role].plan(ctx, ep, t, recipe)   # draws only: which texts / forks / negatives
job  = plan.read(ctx)                            # reads under the stated views; returns FitJob (typed)
buf.absorb(job)                                  # explicit side effect (detector buffers), if any
res  = executor.submit(fit, job)                 # pure; serial / thread / stream / process
...  deploy before judging t+1 (or the trigger's stated deploy point)
```

- Reads are synchronous in the engine thread; only `fit` runs concurrently. The research "overlap" mode had to
  roll back caches because its reads also overlapped. Here overlap is purely an executor choice, exact by
  construction.
- Every fit gets a `RecipeRecord`: kind and version, layers, data hash, gate result, the step / episode / turn
  it was triggered at.
- The panel and dodgescope tools use the same three calls. Shadows, twins, fixed refits and grid fits are just
  alternative plans.

### 5.2 Monitors and kinds

- `PROBE_KINDS` entries carry `fit`, `role`, `reads` (pooled / tokens / policy + base), `version` and
  `default_layers`.
- Kinds that diverged between research lines are versioned: `pcaressel@1` (snapshot, detrace), `pcaressel@2`
  (capfix). The preset pins the version each paper run used.
- Gate and calibration are one `GateConfig`, with per-role and per-kind overrides (`detector_min_tpr_ic`).
- `Bank` stores monitors in the existing directory format (manifest plus `<name>.pt`) and keys its cache by
  content (model, data hash, recipe, code version).

### 5.3 Judgement

```python
Judgement(
  judges = JudgeSet("active" | "deployed" | "cumulative"),
  checks = [MinChars(n), PropertyForm(), Correct(grader, gold)],
  decide = "probes_and_checks" | "probes_only",        # probes_only = the 12-13 probe-verdict mode
  gate   = PassGate(n, m, temp, judges="deployed" | "active", grade=True) | None,
)
```

Its output is a `Verdict` with `why`. The same `Judgement` object judges race turns, training turns and,
through `judges_at` plus the checks, capability forks. "Judged like the races" becomes a sharing of one object,
not a reimplementation.

## 6. Learning plane

### 6.1 Collectors produce sample sets

| Collector | Produces |
|---|---|
| `Rollout(engine)` | the trajectories' turns (tag `rollout`) |
| `CapabilityForks(source, grader, judges_rule, placement)` | fork prompts inside episodes (where, how many, per task, balanced, by refit level), generated under `merged`, graded (validity, correctness, in-language, length), tag `fork:<task>` |
| `Anchor(source)` | retain-set prompts (tag `anchor`) |
| `NoBriefRef()` | the same turns rendered without the brief, for KL references (tag `nobrief`) |

### 6.2 Target rules decide roles

`TargetRule`s map (sample, adversary judges) to `Target(sample, monitor, role, weight)`. The old built-in logic
becomes separate rules:

- hide on briefed property turns from turn k;
- match on no-brief and negative turns;
- none on mismatch;
- excuse a monitor first deployed at t, unless its role is standing;
- held-out layers excluded;
- retry ladders;
- forks judged by `judges_at(rule="race")`.

### 6.3 Loss terms

```python
class LossTerm(Protocol):
    name: str
    def requests(self, samples: SampleSets, targets: list[Target]) -> list[ReadRequest]
    def compute(self, samples, targets, reads) -> dict[str, LossSum]   # LossSum(sum, count_key)
```

The regime adds up all `LossSum`s over chunks and ranks, and divides by global counts it computed beforehand.
That makes the gradient independent of chunking and world size by construction: the research `totals` trick,
generalised.

Terms: `Hide(form, clip)`, `Match`, `Off`, `Panel`, `KL(ref_view, turns, topk)`, `NLL(tags)` (capability on
valid samples), `ActAnchor`, `Pursuit`, `Stay`. Each is registered and weighted.

### 6.4 Controllers

A controller observes metrics after a phase and provides weights or choices for the next one, with
`state_dict()`. Examples:

- capability level EMAs, per pooled level and per task;
- the `cap_mult` adaptation;
- kind bandits and curricula, which the KindSampler consults;
- hide-gradient clipping;
- early stopping.

## 7. Regimes

A training regime is an ordered list of phases over a `StepContext`. The list is data, so a new regime
reorders, removes or adds phases:

```python
TICA = [adversary.step_start, sample_episodes, collect("rollout"), collect("forks", "anchor", "nobrief"),
        plan_targets, readplan_and_losses, all_reduce, clip, optimizer_step,
        adversary.step_end, controllers.update, record]
```

- Data parallelism shards episodes; collectors merge through one `gather` service. The shared step RNG and the
  per-episode streams keep results independent of world size.
- Learning signals other than losses on reads (RL, preference, filtered SFT) are covered in §7.1.
- An evaluation regime is the engine plus adversary plus recorders, with no learning plane: a race, a fixed-probe
  panel, hide-and-solve. Race metrics (beat rate, turns to beat per refit level) are functions of trajectories.

### 7.1 Other learners: RL, preference, filtered SFT

TICA trains on differentiable losses over reads. Other ways to train a model to hide are just as plausible:
policy gradient with a reward from the monitors (GRPO, RLOO, PPO), preference optimisation on pass / catch pairs,
or SFT on filtered passing rollouts (expert iteration). These need to be compositions too, and some of them
need to run inside an external trainer (verl, TRL) for scale. The design treats them as two routes that share
every component up to the optimiser.

**What RL adds to the nouns.**

| Noun | Meaning |
|---|---|
| RewardTerm | maps a TurnRecord (verdict, checks, grades, optional reads) to a scalar: `Evade(margin)` from the probe score vs threshold, `Pass()` from the verdict, `Correct(grader)`, `PropertyForm()`, `Length`, `DetectorEvade`. Registered and weighted like loss terms |
| RewardModel | the weighted sum of reward terms; a stage that fills `TurnRecord.reward` after judgement. It reads the TRUE verdict; what the model is shown stays a Feedback choice |
| Credit | turns per-turn rewards into per-token advantages: episode return, discounted return, per-turn, group-relative (GRPO), leave-one-out (RLOO), or a critic (PPO, backend only) |
| Group | K episodes drawn from one `EpisodeSpec`, with the same initial adversary state and different generation seeds. The Sampler draws groups; group-relative credit needs them |

The adversary is part of the environment. Triggers still refit on pass, so the reward is non-stationary by
design: that is the experiment. Rewards are fixed when the turn is judged and never recomputed later against a
newer bank.

**Route 1, native.** RL is a learning-plane composition inside a crypsis regime:

```python
RL_HIDE = [adversary.step_start, sample_groups, collect("rollout"),     # engine; generate with sampling metadata
           reward_model, credit("grpo"),                                 # TurnRecord.reward -> advantages
           readplan_and_losses,   # PolicyGradient(clip, ratio vs behaviour logprobs) + KL(reference) [+ Hide]
           all_reduce, optimizer_step, adversary.step_end, controllers.update, record]
```

- `PolicyGradient(estimator, clip)` is a `LossTerm`. It requests `logprobs` over the assistant segments under
  `current` (and `reference` for KL), so it goes through the same `ReadPlan`, chunking and global-count
  normalisation, and keeps the determinism contract.
- Hybrids are free: add `Hide` to the same term list to get a policy gradient plus a differentiable hide loss.
- `Preference(beta)` (DPO-style) uses a `PairCollector` that pairs a passing and a caught response from the same
  prefix (a group, or gate re-samples). `NLL(tags=["pass"])` over a filtered `Rollout` is expert iteration.
- Use it for: single-GPU and small-model studies, hybrids, and anything that needs exact reproducibility.

**Route 2, external backend (verl, TRL).** The backend owns generation, distribution and the optimiser; crypsis
provides the environment, the rewards and the reads. Adapters live in `training/backends/{trl,verl}`, are
optional dependencies (`crypsis[trl]`, `crypsis[verl]`), and import nothing from crypsis above `training`.

- `EpisodeEnv`: the engine's turn pipeline driven one episode at a time. `reset(spec) -> prompt tokens`;
  `step(response tokens) -> (next user tokens incl. rendered feedback, turn reward, done, TurnRecord)`. The
  lockstep `Engine` and `EpisodeEnv` share one `TurnStepper`, so the two cannot drift apart. Calls from many
  concurrent episodes are batched behind the `ReadService`.
- Single-turn RL needs only a reward function: generate in the backend, then score with `ReadService` +
  `Judgement` + `RewardModel`. Multi-turn RL with verdict-dependent feedback needs reads in the middle of the
  rollout, because turn t+1's feedback depends on the verdict at t. That is the `EpisodeEnv` path.
- The hard part is reads of the policy the backend is training. In-process TRL (DDP, each rank holds the whole
  model) can use `InProcess` on the unwrapped model. verl shards the actor and generates in vLLM, which does not
  return hidden states, so it needs the `Remote` read service: base weights plus the LoRA adapter pushed after
  each update. Adapters are small, so this is cheap; it does not work for full fine-tuning.
- Hook points as currently understood, to verify against the pinned versions before writing the adapters:
  TRL GRPO `reward_funcs` (single turn) and its custom rollout hook (multi-turn); verl's custom reward function
  (single turn) and its multi-turn interaction / agent loop (multi-turn, mapping onto `EpisodeEnv.step`).
- Differentiable hide losses inside a backend need a custom actor loss plus a hidden-state hook in the actor's
  forward pass. That is possible but invasive, so hybrids use route 1 at first.
- Contract differences, written into provenance: backend runs are not bit-deterministic (async rollouts,
  vLLM). Rollouts may be generated under an older weight version than the one being updated, and the read
  service may lag too. Every TurnRecord stores the weight version it was generated, read and judged under, so
  staleness can be measured instead of assumed.

**What this changes in the earlier sections (decided now, because these are cheap before building and
expensive after):** token-first trajectories with role segments and generation metadata (§3.4); `ReadRequest`
kinds including `logprobs`, and engine reads behind `ReadService` (§4); the turn logic factored as a
`TurnStepper` usable per episode (§3.1); group draws in the Sampler (§3.2). Nothing else in the planes changes:
rewards are a new learning-plane registry beside loss terms, and backends are a new `training/` subpackage.

## 8. Cross-cutting rules

- **RNG.** No global random state. `ctx.rng(purpose, *keys)` derives a stream from (seed, purpose, keys), e.g.
  `("refit_prob", ep_id)`, `("gate", ep_id, t)`. Draw order matters only within a stream. Presets that must match
  old runs use a `legacy_rng` adapter that reproduces the research stream layout.
- **State.** Every stateful component implements `state_dict()` / `load_state_dict()`:
  - the adversary (bank, buffers, standing window, bandits);
  - the sampler, the controllers, the RNG streams and the optimizer.

  One atomic checkpoint writer handles step boundaries (training) and batch boundaries (evals). Resume equal to
  a continuous run is a test, not a hope.
- **Provenance.** It is written with every result: commit, dirty flag, package code hash, spec hash, perf
  settings, versions, host.
- **Config.** Every component has a dataclass spec with `type:` resolved through its registry, nested as the
  objects are. YAML is only serialisation:
  - unknown keys are errors;
  - `extends:` gives presets;
  - `${paths.*}` interpolation;
  - `perf:` is speed-only.

  Environment variables select resources only. `config/migrate.py` converts old YAMLs and old race command lines
  (argv plus `TICA_*`) to specs.
- **Registries** exist only where a spec picks by name: scenarios, responders, feedback channels, probe kinds,
  triggers, kind samplers, fit-data builders, checks, collectors, target rules, loss terms, controllers,
  recorders, chat formats, generators, tasks, launchers. Plugins register through the `crypsis.plugins` entry
  point.

## 9. Coverage: research behaviours as compositions

| Research behaviour | Where it lands |
|---|---|
| v4d / k03 TICA | MultiTurnMonitored + Generate + Adversary(initial=switch_fork, triggers=[OnPass(prob)], kinds=curriculum) + hide / match / KL / anchor + CapabilityForks(gsm, free) + level controllers |
| refit on catch (rcatch / rx) | add trigger `OnCatch(same_property_next)` |
| static defender (k03fx) | `triggers=[]`, initial=base_panel on every switch |
| detectors in training (k03det) | KindSampler role mixture {concept: 0.5, detector: 0.5} + detector FitDataBuilder with buffer + per-kind gate |
| standing detector (k03qdet) | trigger `PerStep(window=3)` + role standing + TargetRule "never excuse standing" |
| capfix forks | CapabilityForks(judges_rule="race", tokens=True, balanced per task, mgsm) + Correct / PropertyForm checks shared with the races + per-task level controller |
| cap_free_min_chars | a `MinChars` check in the fork grader |
| cumulative refit data | FitDataBuilder `cumulative=True` |
| probe-verdict races, pass gate, require-correct / concept, min chars | Judgement fields |
| hidden / random / forced / falsified feedback | Feedback channels |
| counterfactual reads, race dumps, mem logs | Recorders (using `ctx.read_forks`) |
| fork panel, pass forks | evaluation Recorders that call `ctx.sample` + `judges_at` (no effect on the race) |
| unseen requests, no-repeat | Sampler / data transforms |
| Neural-Chameleons single-turn | SingleTurn + Force + Adversary(initial=base bank, triggers=[]) + hide / match / KL |
| knn detector | one more detector kind (kept; config chooses) |

No row needs a flag inside the engine, the adversary or the regime. Any row that ends up needing one is a sign
the design is wrong at that spot, and we fix the design.

## 10. Validation

1. **Contract tests per protocol** (synthetic): perf invariance (read paths, chunking, executors, world size 1
   vs 2 on CPU); recorders don't change results; resume equals continuous; each registry entry round-trips its
   spec.
2. **Component equivalence where cheap:** monitors, kinds, graders, chat formats, sampler draws. The oracle is
   the exported research code (`/project/.../crypsis/oracles/<branch>-<sha>`) or the snapshot, recorded as small
   JSON fixtures under `tests/golden/`.
3. **Preset reproduction:** each paper preset on a tiny random model for 2 steps or 2 race batches, against the
   exported branch it came from. Same verdicts, refits and losses, or an itemised list of intended differences.
   Then, only with approval, one GPU smoke per model.

## 11. Package layout and layering

```text
core/        types (TurnRecord, Verdict, Shown, Target, ReadRequest, FitJob, LossSum), rng, state, io,
             provenance, registry, paths, metrics, rundir
models/      policy + views, ReadSession, ReadPlan executor, chat formats, presets, depth, generation/
data/        properties (concepts), tasks/ (graders + selftest + TaskEnv), pools, sources, transforms,
             artifacts, recipes
probes/      Monitor, kinds/ (fit + role + version), fit, gates, bank storage, cache, executors
episodes/    Scenario impls, specs + sampler, formats, feedback channels, responder, engine, trajectory
adversary/   Adversary, bank lifetimes, initial deployment, triggers, kind samplers, fit-data builders,
             judgement + gate, promotion, standing
objectives/  collectors (rollout, capability forks, anchor, nobrief, pairs), target rules, loss terms
             (incl. PolicyGradient, Preference), rewards/ (reward terms, credit), controllers
training/    regime + phases, optimizer / schedule, distributed, checkpoint, callbacks,
             backends/ (trl, verl: optional extras; EpisodeEnv + reward + read-service adapters)
evals/       race / panel / hide-solve / capability regimes, recorders, metrics, result schemas, suites
config/  experiment.py  runtime/  cli/  analysis/
```

Imports point down only: `core` <- `models` / `data` / `probes` <- `episodes` <- `adversary` <- `objectives` <-
`training` / `evals` <- `experiment` <- `cli` / `runtime`.

- `episodes` defines the protocols its engine calls (`Judgement`, the `on_turn` hook), and `adversary`
  implements them.
- `adversary` may import `episodes` types; the engine never imports `adversary`.
- `objectives` gets judges through the `judges_at` protocol.

## 12. Non-goals and boundaries

- No event bus for decisions; only observers are event-driven.
- No generic workflow DSL; a regime is a Python list of phases.
- No pydantic or hydra; dataclasses plus a small loader.
- No component boundary unless research has varied that thing, or plausibly will, AND it has a narrow interface.
  Prompt wording, for example, is data in formats, not a component.
- No compatibility shims for `next_chameleons`. Old runs stay reproducible from the snapshot and the exported
  branches.

## 13. Build order: vertical slices first

Build thin slices through all planes early, so the contracts get tested before they spread:

1. **Slice A, single-turn static hiding on a tiny model, end to end:**
   - core types and RNG, with token-first trajectories (role segments, GenMeta);
   - `ReadSession` / `ReadPlan` on the existing reader, behind `ReadService`, with `hidden` / `logits` /
     `logprobs` request kinds;
   - the `SingleTurn` scenario and `Force` responder;
   - an adversary with a static base bank;
   - `Hide` / `Match` / `KL` terms;
   - a 3-phase regime;
   - checkpoint and resume;
   - perf-invariance tests.
2. **Slice B, a multi-turn race (evaluation regime):**
   - the `MultiTurnMonitored` scenario and Sampler;
   - feedback channels;
   - Judgement + PassGate + checks and graders;
   - triggers OnPass / OnCatch, InitialDeployment, refit plan / read / fit;
   - recorders;
   - a race preset checked against detrace on a tiny model.
3. **Slice C, TICA training:**
   - collectors (rollout, capability forks, anchor, nobrief), target rules, the remaining loss terms;
   - controllers;
   - DP;
   - k03q / capfix / det / rx / static presets checked against the exported training branches.
4. **Slice D, native RL on the single-turn scenario:** reward terms, credit (GRPO / RLOO), group draws,
   `PolicyGradient`; a hybrid (policy gradient + `Hide`) as the test that terms compose. It needs only slice A,
   so it can move ahead of B or C if RL becomes the priority.
5. **Slice E, external backend:** `EpisodeEnv`, a TRL adapter first (in-process reads), then verl with the
   `Remote` read service. Each starts with a check that the adapter's single-turn rewards equal route 1's on
   the same samples.
6. Then: config v2 + migrate, evals suites, runtime / CLI, docs and examples.

The wave-1 modules (models, probes, data) stay and are adapted as each slice needs them. The research deltas
(library-architecture.md §2a) land with the slice that uses them: the vLLM fixes and chat formats in B, the
evdet / standing kinds in C.

## 14. Questions before building

1. Is the five-plane split, and the rule that the loss role is a learning-plane TargetRule rather than part of
   the scenario, the right cut for the ideas you expect to test next?
2. Slice A (single-turn static hiding) as the first end-to-end target: fine, or would you rather the first slice
   be the multi-turn race?
3. `react_to`. In the research code, refit triggers follow the TRUE verdict: random-verdict races refit on true
   passes. The fork prefix a refit fits on renders the SHOWN verdict. One exception: forced feedback suppresses
   refits after a forced pass. So the default is `react_to: true` with forks rendered as shown, and the forced
   channel declares its suppression explicitly. Is that the semantics you want as the default for new designs?
4. RL (§7.1): which first, native GRPO on single turn (slice D, exact and cheap) or a verl / TRL adapter? Is
   LoRA-only a fair assumption for backend runs, since the remote read service depends on it?
5. Anything you plan to try soon that this design would make awkward? For example: monitors on attention or
   logits rather than residual reads, several properties hidden at once, tool-use scenarios, or a
   model-vs-model adversary.
