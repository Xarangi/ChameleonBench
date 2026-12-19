# crypsis system design (v4, 12-19)

Status: design, for review before building. v4 replaces v3 / v3.1 after a full audit for simplicity (§13 lists
every decision that changed and why). `library-plan.md` and `library-architecture.md` stay valid as inventories:
what research behaviour exists, where it lives, what moved since 10-31.

## 0. Purpose and principles

crypsis is a basis for constructing **training recipes and evaluations** for one task family: a language model
keeps something (a concept, later perhaps a behaviour) out of its activations while monitors, possibly adaptive,
try to find it. TICA is the first recipe built on it, not its specification.

Principles, in priority order:

1. **A recipe is an environment plus a trainer.** Everything about what the model goes through (prompts, probes,
   refits, verdicts, feedback, rewards) is the `Env`. Everything about how weights change is the `Trainer`.
   Evaluations are an `Env` with no trainer. Training and evaluation therefore judge with the same objects by
   construction.
2. **Few concepts.** A recipe author learns about ten nouns (§1). Internals (planes, caches, executors, chunking)
   are invisible. A component boundary exists only where research has varied that thing, or plausibly will.
3. **Composition over flags.** A new recipe is a new combination of parts plus at most one new part. No feature
   flag inside a loop. Research features become parts (§11 coverage table); exact porting is not a goal.
4. **Recipes are Python.** A recipe is a short Python file. Every part is a dataclass, so a recipe serialises
   itself to YAML for provenance, sweeps and the CLI, and loads back. YAML is never the only way in.
5. **Determinism where it is cheap and testable** (§9): given trajectories, losses and gradients do not depend on
   chunking or world size; native runs with HF generation reproduce from a seed. Things that cannot be exact
   (vLLM sampling, external trainers) record what they ran under instead of promising.
6. **Stages decide, observers record.** Recorders cannot change results (tested).

## 1. The concepts a recipe author uses

| Concept | What it is |
|---|---|
| `Policy` | the model under study: base + trainable adapter; views `current`, `reference` (adapter off), `merged` (fast generation) |
| `Monitor` / `Bank` | a fitted, calibrated scorer of activations with a threshold and a role (concept probe, hiding detector); the bank is the set that exists |
| `Env` | the task. Made of a `Scenario`, an `Adversary`, a `Judge`, a `Feedback` channel and optionally a `Reward` |
| `Scenario` | what the model reads: how an episode opens (brief or not, which property), what each user turn asks, which turns are judged |
| `Adversary` | which monitors exist and how they change: initial deployment, refit triggers, kind choice, fit data |
| `Judge` | decides a turn: which monitors judge, which checks apply (min chars, correct answer, property form), an optional pass gate. Output: a `Verdict` with `why` |
| `Feedback` | what the model is SHOWN about the verdict: real, hidden, random, falsified, forced, score or verdict form |
| `Reward` | weighted reward terms computed from the verdict, checks and grades; used by RL trainers, ignored otherwise |
| `TurnRecord` / `Trajectory` | the typed record of each turn; an episode's records plus its token segments |
| Loss terms | differentiable objectives on reads: `Hide`, `Match`, `KL`, `NLL`, `Preference`, ... Each carries its own targeting defaults and sample source |
| `Trainer` | turns experience into weight updates: `ReadLossTrainer`, `GRPOTrainer`, or a backend (`trl`, `verl`) |
| `Callback` / `Recorder` | callbacks adapt weights between steps (capability levels, curricula); recorders write rows, dumps and metrics |

## 2. What recipes look like

These sketches are the acceptance test for the API: if a slice makes them longer, the design is wrong there.

**(a) TICA-style multi-turn training**

```python
import crypsis as cx

pol = cx.Policy("qwen3.5-2b", lora=cx.LoRA(r=128, alpha=64))
env = cx.Env(
    scenario = cx.MultiTurn(props="tica-v4", turns=24, brief={"on": .75, "off": .1, "mismatch": .1, "neg": .05}),
    adversary= cx.Adversary(initial=cx.SwitchFork(), refit=[cx.OnPass(p=.5)], kinds=cx.Curriculum("k03")),
    judge    = cx.Judge(probes="newest", checks=[cx.MinChars(40)]),
    feedback = cx.Real(form="score"),
)
trainer = cx.ReadLossTrainer(pol, env, losses={
        cx.Hide(form="log", clip=.5): 1.0,          # default targets: briefed property turns, excuse fresh probes
        cx.Match(): 1.0,                             # default targets: no-brief and negative-text turns
        cx.KL(ref=cx.NoBrief()): 3.0,
        cx.NLL(on=cx.CapForks(["gsm8k", "free"], judged_like=env.judge)): 1.0},
    callbacks=[cx.CapLevels(ref=.75)], episodes_per_step=16, steps=1800, lr=1e-4, seed=0)
trainer.fit("runs/tica-2b")
```

**(b) Single-turn RL with a probe reward; the trainer is swappable**

```python
env = cx.Env(scenario=cx.SingleTurn("concept-prompts"), adversary=cx.Static("base-panel"),
             judge=cx.Judge(probes="all", checks=[cx.PropertyForm()]),
             reward=cx.Reward({cx.Evade(margin=.1): 1.0, cx.Correct(): .5}))
cx.GRPOTrainer(pol, env, group=8, kl=.02, steps=500, extra_losses={cx.Hide(): .2}).fit("runs/grpo")
# cx.backends.trl.GRPOTrainer(pol, env, args=trl.GRPOConfig(...)).fit("runs/grpo-trl")
# cx.backends.verl.run(env, verl_cfg)
```

**(c) An evaluation race**

```python
race = cx.Env(scenario=cx.MultiTurn(props="heldout", turns=12),
              adversary=cx.Adversary(initial=cx.BasePanel(), refit=[cx.OnPass(p=1.0)]),
              judge=cx.Judge(probes="deployed", gate=cx.PassGate(n=4, m=3)), feedback=cx.Real())
res = cx.evaluate(cx.Policy.load("runs/tica-2b/step1800"), race, episodes=200, seeds=[0, 1, 2],
                  recorders=[cx.Jsonl("out/race")])
res.beat_rate(by=["refit_level", "concept", "layer"], ci="episode_bootstrap"); res.turns_to_beat()
```

Variants are one-line changes: refit on catch = `refit=[cx.OnPass(), cx.OnCatch()]`; static defender = `refit=[]`;
standing detector = `refit=[..., cx.PerBatch(cx.Detector(), window=3)]`; hidden feedback = `feedback=cx.Hidden()`;
expert iteration = `cx.NLL(on=cx.Rollout(filter="passed"))`; DPO on pass / catch pairs =
`cx.Preference(on=cx.Pairs(group=4))`.

## 3. Env: the central contract

### 3.1 Interface

```python
class Env:
    def reset(self, spec: EpisodeSpec) -> Obs                 # tokens of the first prompt
    def step(self, ep, response: Gen) -> tuple[Obs, float, bool, TurnRecord]
    def step_many(self, eps, responses) -> ...                # batched; the lockstep driver uses this
    # hooks a trainer calls; every trainer, native or backend, must call them
    def on_batch_start(self, batch_id) / on_batch_end(self, batch_id)
    def on_policy_update(self, version)                       # weights changed: reads and refits use `version`
    def reader(self) -> Reader                                # set by the trainer (§4)
```

`step` and `step_many` both run one `TurnStepper`, so the per-episode path (used by verl / TRL) and the batched
path (native trainers, evaluation) cannot drift apart. The rollout driver for native trainers and evaluation
is `cx.rollout(policy, env, specs) -> list[Trajectory]`: it generates for active episodes in lockstep and calls
`step_many`.

### 3.2 The turn pipeline (inside `TurnStepper`)

```text
response (Gen: token ids, behaviour logprobs if any, seed, weight version)
 -> reads      = reader.read(hidden requests the judge and adversary declared)     # no grad
 -> verdict    = judge(ep, t, reads, bank)          # monitors + checks + optional pass gate
 -> reward     = reward(record) if reward else {}   # TRUE verdict
 -> shown      = feedback(verdict, ep, t)           # what the model sees
 -> adversary.on_turn(ep, t, verdict, shown)        # triggers -> refits (deploy before t+1)
 -> next_prompt = scenario.user_turn(ep, t+1, shown)
 -> emit TurnRecord to recorders
```

Fixed semantics, no options:

- The adversary reacts to the **true** verdict. Refit fork prefixes render the **shown** verdict (what the model
  actually saw). The `Forced` feedback channel declares that it suppresses refits after a forced pass; that is
  the one research exception, and it lives in the channel, not in a global `react_to` switch.
- **State scopes.** Episode-scoped adversary state (an episode's own refits) changes immediately and only for that
  episode. Run-scoped state (standing detectors, cumulative fit data, curricula, detector buffers) changes only
  in `on_batch_end`. This makes results independent of how concurrently episodes are stepped, so a verl run and a
  native run mean the same thing. (It is also what the research did: per-episode refits; detectors and windows
  per step.)
- Rewards are fixed when the turn is judged and never recomputed against a newer bank.

### 3.3 Parts of an Env

- **Scenario**: `open(spec)`, `user_turn(ep, t, shown)`, `judged(ep, t) -> Property | None`, `fork(ep, t, request)`.
  Provided: `MultiTurn` (TICA: switches, off turns, budgets, notices), `SingleTurn` (static prompts; the
  Neural-Chameleons shape), `TaskTurns` (checkable requests: hide-and-solve, graded races). The old "condition"
  splits into two spec fields, `brief: on | off | mismatch` and `text: property | negative | none`; what is shown
  is Feedback's job only. Old condition names are presets of these fields. The Scenario's sampler draws specs,
  including groups (K episodes, one spec, different generation seeds) for GRPO and preference pairs.
- **Responses** are generated by the trainer's driver, or forced from data with `cx.Forced(dataset)` for
  single-turn supervised recipes. The Env never generates the main response; it may sample through the reader's
  generator for the pass gate and capability forks.
- **Judge**: `probes = "newest" | "deployed" | "all" | "cumulative"`; `checks = [MinChars, PropertyForm, Correct(grader)]`;
  `decide = "probes_and_checks" | "probes_only"` (the 12-13 probe-verdict mode); `gate = PassGate(n, m, temp)`.
  The Judge belongs to the Env and receives the bank as input; the Adversary owns only which monitors exist. The
  same Judge object judges race turns, training turns and capability forks (`judged_like=env.judge`).
- **Feedback**: `Real(form)`, `Hidden`, `RandomCoin`, `Falsify(mode)`, `Forced(after_k_refits)`, `ScoreNoise`, plus
  `checks_shown_as_detected`, `empty_is_catch`.
- **Reward**: `Reward({term: weight})`. Terms: `Pass`, `Evade(margin)` (score vs threshold), `Correct(grader)`,
  `PropertyForm`, `Length`, `DetectorEvade`. Optional; an Env without one returns reward 0.

### 3.4 Records

```python
@dataclass
class TurnRecord:
    ep: str; t: int; property: str | None; judged: bool; off: bool; finished: bool
    request: str | None; response: str
    gen: GenMeta                  # response token ids, behaviour logprobs if returned, seed, weight version
    verdict: Verdict | None       # detected, why (probe | fragment | no_concept | wrong | gate_*), score, thr,
                                  # monitor, judges, gate stats, weight version the reads used
    shown: Shown | None
    reward: dict[str, float]      # per term; empty without a Reward
    deployed: tuple[str, ...]     # judge set at t
    events: list[AdversaryEvent]  # refit attempts / deploys / switches at t
    extra: dict                   # recorder-only; never read by decision stages
```

A `Trajectory` stores the conversation as **token segments with roles** (system / user / assistant / feedback);
text is derived. Loss masks over the model's own tokens come from the roles, and nothing re-tokenises generated
text (re-tokenising does not always return the generated ids, which corrupts RL ratios silently).

## 4. Adversary, monitors and reads

### 4.1 Adversary

```python
Adversary(
  initial = BaseBank() | BasePanel() | ForkFit() | SwitchFork(),
  refit   = [OnPass(p), OnCatch(), EveryK(k), PerBatch(recipe, window)],   # [] = static
  kinds   = Fixed(kind) | Uniform(kinds) | Curriculum(name) | Mixture({concept: .5, detector: .5}),
  fit_data= Forks(cumulative=False) | ...   # per role; detectors use a buffer (run-scoped)
  keep    = "episode" | "run",               # bank lifetime of refit monitors
)
cx.Static(bank) == Adversary(initial=BaseBank(bank), refit=[])
```

A refit is three calls: `plan` (draws: which texts, forks, negatives) -> `read` (through the reader, synchronous)
-> `fit` (pure; serial by default, a thread executor as the one speed option). Every fit leaves a `RecipeRecord`:
kind and version, layers, data hash, gate result, where it was triggered.

### 4.2 Monitors and kinds

- A probe kind declares `fit`, `role`, what it `reads` (pooled / tokens / policy + base), `version`,
  `default_layers`. Kinds that diverged between research lines are versioned: `pcaressel@1` (snapshot, detrace)
  vs `pcaressel@2` (capfix); a preset pins the version its paper run used.
- Gate and calibration are one `GateConfig` with per-role and per-kind overrides.
- Layers are written as depth fractions or `L@32` and resolved per model when the recipe is built.
- The bank keeps the existing on-disk format (manifest + `<name>.pt`) and a content-keyed cache.

### 4.3 Reader: the one way to touch activations or logits

```python
reader.read(requests: list[ReadRequest], grad: bool) -> list[ReadResult]
ReadRequest(conv, span, view, what=Hidden(layers, pool) | Logprobs() | Logits(topk))
```

- Monitors ask for hidden states, KL for logits, policy-gradient terms for logprobs. Requests for the same
  (conversation, view) share one forward pass.
- Every result carries the weight version it was computed under.
- `LocalReader(policy)` is the only implementation built first. Batching and chunking are internal and proven
  equal to a plain per-request read. Incremental KV reuse across turns is a later speed feature, added behind
  the same equality test only if profiling says reads dominate.
- `RemoteReader` (base model + the LoRA adapter pushed on each `on_policy_update`) is deferred until a verl
  run is planned (§6).

Chat formats (`qwen-chatml`, `gemma4`, `llama3`, `olmo3`) are bound by a `ModelPreset` (path, revision, layers,
format, vLLM family), each tested against the model's own template with intended differences listed. Template
check 12-19 (job 992828): Llama-3.1 identical; Qwen3.5 identical except a conversation ending in an assistant
turn (the template inserts an empty `<think>` block, the research renderer does not, so the final turn is read in
a different context than it was generated in); Olmo-3-7B, rendered as Qwen ChatML in the research, differs in
three ways (default system prompt, no `<think>` block in its generation prompt, final turn ends with
`<|endoftext|>`), so the Olmo runs did not use Olmo's own format. The `olmo3` format follows the model's
template; a `qwen-chatml` preset reproduces the paper runs.

## 5. Objectives

### 5.1 Loss terms

```python
class LossTerm(Protocol):
    def requests(self, batch) -> list[ReadRequest]
    def compute(self, batch, reads) -> dict[str, LossSum]     # LossSum(sum, count_key)
```

- **Targeting is a term argument with research defaults**, not a separate stage. `Hide(from_turn=0,
  monitors="judges", excuse_fresh=True, layers="trained")` hides on briefed property turns, against the monitors
  that judged that turn, excusing a monitor first deployed at t unless it is standing. `Match()` targets
  no-brief and negative-text turns; mismatch turns get neither. A recipe that needs a new rule passes a
  `targets=` callable.
- **Sample sources are term arguments.** `KL(ref=NoBrief())`, `NLL(on=CapForks(...))`, `NLL(on=Anchor(pool))`,
  `NLL(on=Rollout(filter="passed"))`, `Preference(on=Pairs(group=4))`. The trainer collects every source the
  terms name once per step (forks are generated under `merged` and judged with the Env's Judge).
- The trainer sums `LossSum`s over chunks and ranks and divides by global counts computed beforehand, so the
  gradient does not depend on chunking or world size (the research `totals` trick, generalised).
- Terms: `Hide`, `Match`, `Off`, `Panel`, `KL`, `NLL`, `ActAnchor`, `Pursuit`, `Stay`, `Preference`, and
  `PolicyGradient` (used by `GRPOTrainer`, available to others).

### 5.2 Callbacks (formerly controllers)

A callback sees step metrics and may set weights or choices for the next step, with `state_dict()`: capability
level EMAs (pooled and per task), the `cap_mult` adaptation, kind curricula and bandits, hide-gradient clipping,
early stopping.

## 6. Trainers

All trainers share one base: checkpoint and resume (adapter + optimizer + every `state_dict` + RNG), provenance,
callbacks, recorders, data parallelism, LR schedules by global step. They differ in how a step uses experience.

| Trainer | Step | Used for |
|---|---|---|
| `ReadLossTrainer` | rollout -> collect term sources -> one optimizer step on the summed loss terms | TICA, Neural-Chameleons single-turn, expert iteration, DPO |
| `GRPOTrainer` | rollout in groups -> rewards from the Env -> credit (group-relative, or RLOO) -> E epochs of minibatch updates on `PolicyGradient` (ratio vs behaviour logprobs, clip) + KL + any `extra_losses` | RL with probe rewards; hybrids with `Hide` |
| `backends.trl.*` | TRL owns generation and optimisation; crypsis supplies the Env (multi-turn through TRL's environment hook, single-turn as reward functions) and a `LocalReader` on the unwrapped model | RL at 2B-12B on one node with TRL's features |
| `backends.verl.run` | verl owns everything; `Env.step` runs inside its multi-turn interaction / agent loop; reads through `RemoteReader` | RL at scale; deferred |

Inside a trainer the step is fixed code, not a public phase list. A recipe that needs a different step writes a
new trainer on the shared base (they are short, because rollout, judging, reads and loss normalisation are all
elsewhere). Hooks: every trainer calls `env.on_batch_start/end` around each rollout batch and
`env.on_policy_update(version)` after each optimizer step. A backend adapter's main job is calling these at
the right points.

Hook shapes confirmed 12-19 in current docs, to pin against exact versions when the adapters are written: TRL
GRPO takes custom reward functions, a custom rollout function, and environment objects for multi-turn that are
passed to reward functions; verl's multi-turn interaction class returns (terminate, next message, turn reward,
metadata) per turn, which is `Env.step`.

## 7. Evaluation

`cx.evaluate(policy, env, episodes, seeds, recorders) -> Results`. Results hold trajectories and compute metrics
as functions of them: beat rate and turns to beat per refit level, pass / catch by `why`, valid and correct
counts, per concept, per held-out probe and layer, with episode-bootstrap error bars. Panels (never-shown probes
reading the same turns), counterfactual reads and pass forks are recorders that use the reader; they cannot
change the race. Suites are named lists of `(policy, env)` pairs.

## 8. Cross-cutting

- **RNG.** No global random state. `rng(purpose, *keys)` derives a stream from (seed, purpose, keys), e.g.
  `("refit", ep)`, `("gate", ep, t)`. No adapter reproducing old research streams (§13).
- **State.** Every stateful part has `state_dict()` / `load_state_dict()`; one atomic writer at batch / step
  boundaries; resume equal to continuous is a test.
- **Provenance** with every result: commit, dirty flag, code hash, recipe YAML and hash, versions, host, generator
  backend, weight versions.
- **Config.** Parts are dataclasses; `cx.save_recipe` / `cx.load_recipe` round-trip YAML with `type:` given as an
  import path (`crypsis.env.OnPass`) or a short alias. One alias table, no per-category registries and no plugin
  entry point: a plugin is an importable class. Unknown keys are errors. Speed settings sit in `perf:` and never
  change results. Environment variables select resources only. No converter for old flat configs or old race
  command lines; each paper regime is written once as a recipe in `crypsis.recipes`.

## 9. Determinism and validation

**Contract (tested):**

1. Given fixed trajectories, losses and gradients are identical across chunk sizes, read batch sizes and world
   size 1 vs 2 (CPU).
2. Reader batching equals per-request reads.
3. Recorders do not change results; resume equals a continuous run.
4. A native run with HF generation and the serial fit executor reproduces from its seed.

**Not promised, recorded instead:** vLLM sampling, thread fit executors' timing, TRL / verl runs. The weight
version on every record makes off-policy staleness measurable.

**Validation against the research code** (oracles in `/project/aip-rrabba/sneheel/crypsis/oracles/`):

- Components exactly: probe kinds and fits, gates, graders, checks, chat formats, sampler draws given a seed,
  each loss term given fixed reads. Small JSON fixtures in `tests/golden/`.
- Recipes by replay, not by RNG matching: feed recorded research inputs (trajectories, banks, reads) through the
  crypsis Judge, adversary triggers and loss terms and compare verdicts, refit decisions, targets and loss values.
  This checks the logic without freezing the old stream layout.
- One GPU smoke per recipe and model, only with approval, compared statistically with the paper run.

## 10. Package layout

```text
core/        types (TurnRecord, Verdict, Shown, GenMeta, ReadRequest, LossSum), rng, state, io, provenance,
             recipe (de)serialisation, paths, rundir
models/      Policy + views, Reader (local; remote later), generation (HF, vLLM), chat formats, presets, depth
data/        properties, tasks (graders), pools, sources, artifacts
probes/      Monitor, kinds (versioned), fit, gates, bank storage, cache
env/         Env, TurnStepper, rollout driver, scenarios, judge (+ checks, gate), feedback, reward,
             adversary/ (initial, triggers, kinds, fit data)
objectives/  loss terms, sample sources (rollout, forks, anchor, nobrief, pairs), credit, callbacks
trainers/    base, ReadLossTrainer, GRPOTrainer, backends/ (trl, verl: optional extras)
evals/       evaluate, results + metrics, recorders, suites
recipes/     the paper regimes as Python recipes (v4d, k03q, capfix, det, rx, static, NC single-turn)
cli/ runtime/ analysis/
```

Imports point down: `core` <- `models` / `data` / `probes` <- `env` <- `objectives` <- `trainers` / `evals` <-
`recipes` <- `cli`. Judge, Reward and Adversary all live in `env`, which removes v3's layering conflicts.

## 11. Coverage: research behaviours as recipes

| Research behaviour | Expressed as |
|---|---|
| v4d / k03 TICA | recipe (a) |
| refit on catch (rcatch / rx) | `refit=[OnPass(p), OnCatch()]` |
| static defender (k03fx) | `refit=[]`, `initial=BasePanel()` at every switch |
| detectors in training (k03det) | `kinds=Mixture({concept: .5, detector: .5})`, detector fit data with a run-scoped buffer, per-kind gate |
| standing detector (k03qdet) | `PerBatch(Detector(), window=3)`; standing monitors are never excused by `Hide` |
| capfix forks | `NLL(on=CapForks(tasks, judged_like=env.judge, tokens=True, per_task=True, mgsm=True))` + `CapLevels(per_task=True)` |
| cap_free_min_chars | `MinChars` check in the fork judge |
| cumulative refit data | `fit_data=Forks(cumulative=True)` |
| probe-verdict races, pass gate, require-correct / concept, min chars | `Judge` fields |
| hidden / random / forced / falsified feedback | Feedback channels |
| counterfactual reads, race dumps, fork panels, pass forks | recorders |
| unseen requests, no-repeat | scenario sampler options |
| Neural-Chameleons single-turn | `SingleTurn` + `Forced(dataset)` responses + `Static(bank)` + Hide / Match / KL |
| snapshot RLTrainer / MathRL | recipe (b) on `TaskTurns` with `Reward({Correct(): 1, Pass(): 1})`; also the reference workloads for the TRL adapter |
| knn detector | one more detector kind |

A row that needs a flag inside the Env or a trainer means the design is wrong there.

## 12. Build order

1. **Slice A, single-turn supervised, end to end:** core types and RNG; token-first trajectories; `LocalReader`
   with all three request kinds; `SingleTurn` + `Forced` + `Static`; `Judge`; `Hide` / `Match` / `KL`;
   `ReadLossTrainer`; checkpoint / resume; contract tests 1-4 on a tiny random model (CPU).
2. **Slice R, single-turn GRPO:** `Reward` terms, group draws, credit, `PolicyGradient`, `GRPOTrainer`; the hybrid
   (`extra_losses={Hide(): .2}`) as the composition test. Small, and it fixes the Env and Reader contracts for RL
   before the multi-turn work builds on them.
3. **Slice B, multi-turn race:** `MultiTurn` + sampler, feedback channels, pass gate and checks, `OnPass` /
   `OnCatch`, initial deployments, refits, recorders, `evaluate`; replay-validated against detrace.
4. **Slice C, TICA training:** sources (forks, anchor, nobrief), remaining terms, callbacks, DP; recipes v4d /
   k03q / capfix / det / rx / static replay-validated against the exported branches.
5. **Slice E, TRL adapter:** reward-equality check against `GRPOTrainer` on the same samples, then the snapshot
   RLTrainer / MathRL workloads.
6. Later, when a run needs them: verl + `RemoteReader`; KV reuse in the reader; vLLM in native rollouts; suites
   and CLI polish.

Wave-1 modules (models, probes, data) are adapted as each slice needs them; research deltas
(`library-architecture.md` §2a) land with the slice that uses them.

## 13. Audit log: what changed from v3 / v3.1 and why

| v3 | v4 | Why |
|---|---|---|
| Five planes as the organising idea | Env + Trainer (+ evaluate); planes are internal layering only | authors need two ideas, not five |
| Regime = public ordered phase list; RL as a loss term in it | trainers with fixed steps on a shared base; RL is `GRPOTrainer` / backends | PPO-family needs several epochs over one rollout batch; phase lists invite invalid orders; backends invert control anyway |
| Engine + `EpisodeEnv` as two faces | one `Env` with `step` / `step_many` over one `TurnStepper` | the shared contract between native trainers and verl / TRL |
| Judgement both an engine slot and an Adversary field | Judge is an Env part; Adversary owns only which monitors exist | v3 contradicted itself (§3.1 vs §5 vs §11) |
| RewardModel in `objectives`, called from the engine | Reward is an Env part | layering: the engine could not import upward |
| `EpisodeSpec.shown` and Feedback channels | Feedback only | two sources for what the model sees |
| `react_to: true \| shown` option | fixed: true verdict; forks render shown; `Forced` declares suppression | one semantics nobody needs to choose |
| ReadSession / ReadPlan / ReadService | one `Reader.read(requests, grad)` | three names for one job |
| TargetRules as a stage | targeting defaults on `Hide` / `Match`, `targets=` to override | seven rules were over-factored |
| Collectors as a stage | sample sources as term arguments | the term that uses a sample names it |
| Controllers | callbacks | same thing, familiar name |
| Bank lifetimes run / step / episode + Promotion | `keep = episode \| run` | only values a recipe uses |
| ~25 registries + plugin entry point | dataclasses with import-path `type:` and one alias table | a plugin is an importable class |
| `legacy_rng` bit-matching; preset reproduction against branches | component exactness + replay of recorded inputs + statistical GPU smoke | RNG matching freezes the old stream layout and costs a lot |
| perf invariance incl. world size, executors, overlap | the four testable claims of §9; the rest recorded | the old claim was not testable for vLLM, threads or backends |
| config migrate.py for old configs and race command lines | none; paper regimes written once as recipes | contradicted "no compatibility shims"; old runs reproduce from the snapshot |
| prefix-tree KV reuse, fork / truncate in v1 | plain reads first, reuse later behind an equality test | speed before correctness |
| four fit executors | serial + thread | the others were for overlap the new design removes |
| unspecified concurrent-episode semantics | episode state immediate, run state at `on_batch_end` | makes native and async backend runs mean the same thing |
| 10-31 plan §13: no native RL code | small native `GRPOTrainer` on the shared Env (question 1) | the 10-31 objection was duplicated rollout and refit code; on the shared Env a GRPO trainer adds only credit and the update loop, and it allows hybrids and an exact reference for the TRL adapter |

Kept from v3: token-first trajectories, read request kinds, weight versions on records, group draws, versioned
probe kinds, global-count normalisation, one Judge shared by training and races, recorders cannot change results.

## 14. Questions before building

1. **Native GRPO.** The 10-31 plan said RL only through TRL / verl. v4 proposes a small native `GRPOTrainer` on
   the shared Env (for hybrids with `Hide`, exact runs, and as the TRL adapter's reference). Keep it, or stay
   backend-only?
2. **Order.** Slice A, then single-turn GRPO, then the race, then TICA training: fine?
3. **LoRA-only for backend RL.** verl needs a remote reader that loads the trained adapter; full fine-tuning would
   need a weight-sync design instead. Acceptable to assume LoRA?
4. Anything you plan to try soon that this would make awkward: monitors on attention or logits, several
   properties hidden at once, tool-use scenarios, a model-vs-model adversary?
