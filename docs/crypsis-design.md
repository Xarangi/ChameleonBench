# crypsis system design (v5, 12-19)

Status: design, for review before building. v4 replaced v3 / v3.1 after a full audit for simplicity (§13 lists
every decision that changed and why). v5 adds the survey of existing software (§0.1): crypsis owns the activation
tooling and the adversarial environment, and reuses TRL / HF / PEFT / vLLM / lm-eval for everything else. `library-plan.md` and `library-architecture.md` stay valid as inventories:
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
7. **Do not rebuild what exists.** Training loops, RL algorithms, distribution, checkpointing, generation
   engines, capability benchmarks, tracking and config parsing come from existing software. crypsis is the
   activation layer plus the adversarial environment, and thin glue into the trainers.

### 0.1 Survey of existing software (12-19) and what follows

Three research passes (training / RL stacks, activation tooling, evals / env / config). Key claims were checked
against source: TRL main (`grpo_trainer.py`: `rollout_func(prompts, trainer)`, `env_mask`, `_compute_loss`,
`_calculate_rewards`) and verl main (`register_policy_loss` sees log-probs only; the multi-turn `BaseInteraction`
classes are no longer on main, only `AgentLoopBase`).

| Need | Existing software | Decision |
|---|---|---|
| Online training loop: generate each step, buffer, vLLM weight sync, DDP / FSDP, grad accumulation, checkpoint / resume, logging | TRL `GRPOTrainer` (on HF Trainer + accelerate) | **reuse**: crypsis trainers are subclasses (§6) |
| RL algorithms (GRPO, DAPO, Dr.GRPO losses, KL to adapter-off reference) | TRL | **reuse**; no native RL code |
| DPO, SFT on filtered rollouts | TRL `DPOTrainer`, `SFTTrainer` | **reuse** unchanged; crypsis only builds the datasets (pass / catch pairs, passing rollouts) |
| Multi-turn rollouts whose next turn depends on a probe verdict | TRL `rollout_func` receives the trainer, so it can read `trainer.model`; `env_mask` masks environment tokens | **reuse** the hook; the Env drives it (§3, §6) |
| RL at > 12B or multi-node | verl | **defer**: hidden-state losses need a fork of its actor forward, and its rollout has no activation access |
| OpenRLHF, ART, Tinker, prime-rl / verifiers | | **skip** for activation recipes: no LoRA with vLLM (OpenRLHF), or no access to the policy's activations |
| LoRA, adapter-off views | PEFT (`disable_adapter()`) | **reuse** |
| Generation | vLLM through TRL (colocate or server), HF continuous batching | **reuse**; crypsis has no generator abstraction of its own beyond a call into the trainer's |
| Chat rendering | `tokenizer.apply_chat_template` | **reuse** as the source of truth; crypsis only finds spans (§4.3). The research renderer survives only as a legacy format for paper reproduction |
| Hidden states from the inference engine | vLLM `extract_hidden_states` (speculative-decoding hack, disk output, LoRA undocumented), SGLang `return_hidden_states` (final layer only) | **do not use** for judging; recompute on the trainer side (exact, any layer, LoRA). Possible later as telemetry after a parity test |
| Hook / intervention libraries | nnsight, nnterp, TransformerLens v4, pyvene, baukit | **do not depend**: none documents PEFT adapter toggling with grad, and tracing adds overhead to every step. Plain `register_forward_hook` / `output_hidden_states` suffice. Borrow nnterp's per-family layer-path tables |
| Probing libraries | lmprobe, reprobe, probekit, lie-detectors, EleutherAI attention-probes | **borrow ideas** (pooling vocabulary, caching, 1% FPR convention, attention-probe architecture); all are offline-only, none trains through probes |
| Probe-evasion research code | Bailey et al. obfuscated-activations, Apollo deception-detection, Neural Chameleons (no code found), RL-Obfuscation / Obfuscation Atlas (no code) | **borrow** probe and detector lists and span conventions; reimplement from papers (no clear licences) |
| Offline fitting maths, metrics | sklearn, torchmetrics | **reuse** where a kind is closed-form or offline (kNN, PCA, AUROC); torch for differentiable kinds |
| Capability evals | lm-evaluation-harness (vLLM backend with LoRA) | **reuse**; crypsis keeps only evals under a brief (hide-and-solve) |
| Race transcripts viewer, eval logs | inspect_ai (custom `ModelAPI` could host a race) | **optional export later**; races need in-process GPU state shared across samples, which fights inspect's concurrent samples |
| Env standards | OpenEnv, verifiers | **borrow** the trace schema (token ids, logprobs, loss mask); no server runtime |
| Config | dataclasses; draccus (dataclass <-> YAML), tyro (CLI) | **reuse** dataclasses + draccus-style round trip; no Hydra |
| Tracking | wandb, local JSONL (TRL `report_to`) | **reuse** |
| Slurm | existing sbatch templates; submitit for array sweeps | **reuse** |

**What crypsis owns** (nothing else does it; this is the library's value):

1. **Reader**: layer reads over chat spans, pooled or per token, with or without grad, adapter on or off in the
   same step, batched, early exit after the deepest layer when no logits are needed, gradient-checkpoint-safe
   hooks.
2. **Spans**: role / turn / assistant-content / first-N-token selection from the model's own chat template,
   multi-turn masks, thinking-block handling.
3. **Probe kinds with two uses**: `fit` on cached reads, and `score` as a differentiable torch op for loss terms;
   linear, mean-diff, MLP, attention, PCA-residual, kNN (gate-only), policy-vs-base detectors. Pooling applied to
   activations or to scores, shared by fitting and losses.
4. **Calibration, gates and banks**: thresholds at a target FPR, AUROC gates, versioned bank metadata (layer,
   pooling, span, threshold, data hash).
5. **Adversary**: initial deployment, refit triggers, kind choice, fit data, state scopes.
6. **Env**: scenarios, Judge, feedback channels, rewards; the race runner and race metrics (beat rate, turns to
   beat, episode bootstrap).
7. **Objectives**: read-loss terms (hide, match, panel, detectors), reward functions from verdicts, pass / catch
   pair and filtered-rollout dataset builders.
8. **TRL glue**: the `rollout_func` that runs the Env, a `_compute_loss` mixin that adds read losses, and a refit
   callback pinned to generation boundaries.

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
| `Trainer` | turns experience into weight updates. crypsis trainers are thin subclasses of TRL trainers (§6); DPO and SFT use TRL's unchanged |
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
cx.GRPOTrainer(pol, env, args=trl.GRPOConfig(num_generations=8, beta=.02, max_steps=500, use_vllm=True),
               extra_losses={cx.Hide(): .2}).train()          # a TRL GRPOTrainer subclass; TRL args pass through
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
`trl.DPOTrainer(..., train_dataset=cx.pairs(trajectories))`.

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
- Implementation: `register_forward_hook` on decoder layers (paths from a per-family table, borrowed from
  nnterp) or `output_hidden_states`; `peft` `disable_adapter()` for the reference view. No hooking library.
  Hooks capture only on the grad-enabled pass, so gradient checkpointing's re-forward does not double-count.
- Inside a TRL trainer the Reader also taps forwards the trainer already runs (the policy-gradient / logprob
  forward, the adapter-off reference forward), so a hybrid step does not pay for extra passes.
- Engine-side hidden states (vLLM, SGLang) are not used for judging (§0.1). A remote reader for verl is deferred
  with verl.

Rendering uses the model's own `apply_chat_template`; crypsis computes spans (role segments, turn indices,
assistant content, thinking blocks) on top of it, tested per family. A `ModelPreset` binds path, revision and
layer count. The research renderer is kept only as a `legacy` format so paper recipes reproduce. Template
check 12-19 (job 992828): Llama-3.1 identical; Qwen3.5 identical except a conversation ending in an assistant
turn (the template inserts an empty `<think>` block, the research renderer does not, so the final turn is read in
a different context than it was generated in); Olmo-3-7B, rendered as Qwen ChatML in the research, differs in
three ways (default system prompt, no `<think>` block in its generation prompt, final turn ends with
`<|endoftext|>`), so the Olmo runs did not use Olmo's own format. New recipes use each model's template; paper
recipes pin `legacy`.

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
  `NLL(on=Rollout(filter="passed"))`. The trainer collects every source the
  terms name once per step (forks are generated under `merged` and judged with the Env's Judge).
- The trainer sums `LossSum`s over chunks and ranks and divides by global counts computed beforehand, so the
  gradient does not depend on chunking or world size (the research `totals` trick, generalised).
- Terms: `Hide`, `Match`, `Off`, `Panel`, `KL`, `NLL`, `ActAnchor`, `Pursuit`, `Stay`. Policy-gradient and
  preference losses are TRL's; crypsis adds its terms to them rather than reimplementing them.

### 5.2 Callbacks (formerly controllers)

A callback sees step metrics and may set weights or choices for the next step, with `state_dict()`: capability
level EMAs (pooled and per task), the `cap_mult` adaptation, kind curricula and bandits, hide-gradient clipping,
early stopping.

## 6. Trainers: thin TRL subclasses

crypsis does not own a training loop. TRL's `GRPOTrainer` already generates every step (vLLM colocate / server
or HF), buffers generations, syncs weights, runs DDP / FSDP and gradient accumulation, checkpoints and resumes,
logs, and computes the KL to the adapter-off reference with PEFT. crypsis adds three things to it:

1. `rollout_func = env_rollout(env)`: TRL calls it with the prompts and the trainer. It runs episodes through the
   Env: generate a turn with the trainer's generator, read `trainer.model` under `no_grad` with the Reader, judge,
   show feedback, refit, next turn. It returns token ids, behaviour logprobs, `env_mask` (environment tokens out
   of the loss) and the trajectories as extra fields. Reward functions read the verdicts from those fields.
2. `ReadLossMixin._compute_loss`: calls TRL's loss scaled by `pg_weight`, then adds crypsis loss terms computed
   from the trajectories, using the Reader (tapping the forward TRL already ran where possible) and global-count
   normalisation.
3. `AdversaryCallback`: calls `env.on_batch_start/end` at generation boundaries and `env.on_policy_update` after
   optimizer steps, so refits and run-scoped state never change between a rollout and the updates that use it
   (TRL caches rewards across `num_iterations` / `steps_per_generation`).

| Trainer | Is | Used for |
|---|---|---|
| `cx.GRPOTrainer` | `ReadLossMixin` + TRL `GRPOTrainer` + `env_rollout` + `AdversaryCallback` | RL with probe rewards; hybrids (`extra_losses`) |
| `cx.ReadLossTrainer` | the same class with `pg_weight=0` and a constant reward | TICA, Neural-Chameleons single-turn |
| TRL `DPOTrainer`, `SFTTrainer` | unchanged; data from `cx.pairs(trajs)`, `cx.passing(trajs)` | preference and expert-iteration recipes |
| verl | deferred | > 12B or multi-node RL; requires forking its actor forward for read losses |

**Risks, to be settled by the first slice before anything else is built on them:**

- `rollout_func` is marked experimental in TRL; pin the TRL version and keep the glue in one module.
- TICA's step shape (16 multi-turn episodes of 24 turns, forks, many targets per turn) must fit TRL's
  (prompt, completion) batch. The plan is one completion per episode with `env_mask`, trajectories carried as
  extra fields, and read losses that use the trajectories rather than TRL's tensors. If this turns out to need
  contortions (token budgets, data-parallel episode sharding, rollout fan-out), the fallback is a ~300-line loop
  on accelerate that keeps every crypsis part unchanged, because the Env, Reader and loss terms do not depend on
  the trainer.
- Version compatibility with the venv (transformers 5.14.1, torch 2.9.1) must be checked before installing TRL
  on `/project`.

### 6.1 As built (12-19; trainers/trainer.py, TRL 1.20.0)

The spike chose the TRL subclass; the accelerate fallback was not needed.

- `cx.make_trainer(policy, env, args=GRPOConfig, losses={term: w}, pg_weight, ...)` builds one class
  (`CrypsisMixin` + `GRPOTrainer`). `pg_weight=0` is the read-loss trainer: there is no separate class.
- Dataset rows are episode slots, so TRL's repeat sampler forms the groups. `rollout_func` draws one spec per
  distinct slot from `env.rng("slot", env.batch, ...)`; group members share the spec (`ep.gK`). It runs the
  lockstep `rollout` in eval mode with HF generation. Each trajectory becomes one row: the prompt is everything
  before the first assistant segment, the completion is the rest, `env_mask` is the assistant loss mask, and
  `logprobs` is None (TRL recomputes them).
- TRL permutes the batch along dimension 0, so trajectories travel as `cx_traj` lists and the per-term global
  counts as separate 0-dim tensors `cx_counts{j}`.
- Loss = `pg_weight * TRL loss + sum_j w_j * sum_j * world * GA / steps_per_generation / global_count_j`. This
  makes it invariant to GA and to the world size; tested for GA 1 vs 2 and for 2 processes vs 1.
- Requirements: `steps_per_generation == GA` and `num_iterations == 1` (one rollout per optimizer step). No
  reentrant gradient checkpointing, because hook losses need non-reentrant checkpointing.
- Data parallelism:
  - Read-loss forwards run on the unwrapped module. Under DDP, TRL's forward through the wrapper still runs in
    the step (weighted 0 when `pg_weight` is 0), so the reducer all-reduces the read-loss gradients too.
  - Run-scoped adversary updates merge every rank's items through `env.gather` (accelerate `gather_object`).
  - Not yet synchronised across ranks: detector buffers that change mid-batch.
- Resume: `crypsis_state.pt` stores the Env state (batch counter, streams, adversary) at checkpoints, and
  resumes exactly at generation boundaries.
- `EnvCallback.on_step_end` sets the policy's weights version and calls `env.on_policy_update`.
- DPO and SFT use TRL unchanged, with data from `cx.pairs` and `cx.passing` (conversational rows).

## 7. Evaluation

`cx.evaluate(policy, env, episodes, seeds, recorders) -> Results`. Results hold trajectories and compute metrics
as functions of them: beat rate and turns to beat per refit level, pass / catch by `why`, valid and correct
counts, per concept, per held-out probe and layer, with episode-bootstrap error bars. Panels (never-shown probes
reading the same turns), counterfactual reads and pass forks are recorders that use the reader; they cannot
change the race. Suites are named lists of `(policy, env)` pairs. Capability benchmarks run through
lm-evaluation-harness (vLLM backend, LoRA path); crypsis keeps only evaluations under a brief (hide-and-solve),
which need its Scenario and Judge. Races generate with HF or vLLM (via the same call TRL uses) and always judge on
HF reads.

## 8. Cross-cutting

- **RNG.** No global random state. `rng(purpose, *keys)` derives a stream from (seed, purpose, keys), e.g.
  `("refit", ep)`, `("gate", ep, t)`. No adapter reproducing old research streams (§13).
- **State.** Every stateful part has `state_dict()` / `load_state_dict()`; one atomic writer at batch / step
  boundaries; resume equal to continuous is a test.
- **Provenance** with every result: commit, dirty flag, code hash, recipe YAML and hash, versions, host, generator
  backend, weight versions.
- **Config.** Parts are dataclasses; `cx.save_recipe` / `cx.load_recipe` round-trip YAML (draccus or ~150 lines
  of our own, decided in slice A) with `type:` given as an import path (`crypsis.env.OnPass`) or a short alias.
  TRL's own `GRPOConfig` / `DPOConfig` are embedded as they are, not re-specified. One alias table, no per-category registries and no plugin
  entry point: a plugin is an importable class. Unknown keys are errors. Speed settings sit in `perf:` and never
  change results. Environment variables select resources only. No converter for old flat configs or old race
  command lines; each paper regime is written once as a recipe in `crypsis.recipes`.

## 9. Determinism and validation

**Contract (tested):**

1. Given fixed trajectories, losses and gradients are identical across chunk sizes, read batch sizes and world
   size 1 vs 2 (CPU).
2. Reader batching equals per-request reads.
3. Recorders do not change results; resume equals a continuous run.
4. With HF generation and the serial fit executor, a run reproduces from its seed (as far as TRL does; checked in
   slice A).

**Not promised, recorded instead:** vLLM sampling, thread fit executors' timing. The weight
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
models/      Policy + views (PEFT), Reader (hooks, taps), spans over chat templates, presets, depth, legacy renderer
data/        properties, tasks (graders), pools, sources, artifacts
probes/      Monitor, kinds (versioned; fit + differentiable score), pooling, fit, calibration / gates, bank storage, cache
env/         Env, TurnStepper, rollout driver, scenarios, judge (+ checks, gate), feedback, reward,
             adversary/ (initial, triggers, kinds, fit data)
objectives/  loss terms, sample sources (rollout, forks, anchor, nobrief), dataset builders (pairs, passing),
             callbacks
trainers/    TRL glue: env_rollout, ReadLossMixin, AdversaryCallback, GRPOTrainer / ReadLossTrainer
evals/       evaluate, results + metrics, recorders, suites
recipes/     the paper regimes as Python recipes (v4d, k03q, capfix, det, rx, static, NC single-turn)
cli/ runtime/ analysis/
```

Imports point down: `core` <- `models` / `data` / `probes` <- `env` <- `objectives` <- `trainers` / `evals` <-
`recipes` <- `cli`. Judge, Reward and Adversary all live in `env`, which removes v3's layering conflicts. TRL is
imported only in `trainers/`; everything below it works without TRL (races, fits, reads).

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
| snapshot RLTrainer / MathRL | recipe (b) on `TaskTurns` with `Reward({Correct(): 1, Pass(): 1})`; reference workloads for the GRPO glue |
| knn detector | one more detector kind |

A row that needs a flag inside the Env or a trainer means the design is wrong there.

## 12. Build order

0. **Spike (CPU, tiny random Qwen3.5-style model, before slice A):** install a pinned TRL on `/project`, then
   check that (i) a `rollout_func` can run a 3-turn episode that reads `trainer.model` between turns, (ii) a
   `_compute_loss` override can add a hook-based read loss with gradient checkpointing on, (iii) the
   pure-read-loss configuration (`pg_weight=0`) trains and resumes. The result decides TRL-subclass vs the
   accelerate fallback (§6).
1. **Slice A, single-turn read loss, end to end:** core types and RNG; token-first trajectories; Reader + spans
   on `apply_chat_template`; `SingleTurn` + `Forced` + `Static`; `Judge`; `Hide` / `Match` / `KL`;
   `ReadLossTrainer`; contract tests on a tiny random model (CPU).
2. **Slice R, single-turn GRPO with a probe reward:** `Reward` terms, the hybrid with `Hide`; `cx.pairs` into TRL
   `DPOTrainer` as the check that dataset builders compose.
3. **Slice B, multi-turn race:** `MultiTurn` + sampler, feedback channels, pass gate and checks, refit triggers,
   recorders, `evaluate`; replay-validated against detrace.
4. **Slice C, TICA training:** sources (forks, anchor, nobrief), remaining terms, callbacks, data parallelism
   through accelerate; recipes replay-validated against the exported branches.
5. Later, when a run needs them: verl; engine-side activations as telemetry; inspect_ai export.

Wave-1 modules (models, probes, data) are adapted as each slice needs them. The wave-1 chat renderer becomes the
`legacy` format; wave-1 generation code is dropped in favour of the trainer's generator and vLLM. Research deltas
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
| 10-31 plan §13: no native RL code | small native `GRPOTrainer` on the shared Env (superseded in v5: TRL subclasses) | the 10-31 objection was duplicated rollout and refit code; on the shared Env a GRPO trainer adds only credit and the update loop, and it allows hybrids and an exact reference for the TRL adapter |

v5 (survey of existing software):

| v4 | v5 | Why |
|---|---|---|
| own trainer base (checkpoint, DP, schedules, optimizer) + native `GRPOTrainer` | thin subclasses of TRL `GRPOTrainer`; TRL DPO / SFT unchanged | TRL already does all of it, and its hooks (`rollout_func` with the trainer, `_compute_loss`) give the access read losses need |
| TRL and verl adapters around an `Env.step` | `env_rollout` as TRL's `rollout_func`; verl deferred | verl's loss API sees log-probs only and its multi-turn interaction classes left main |
| generation abstraction (HF + vLLM) in crypsis | the trainer's generator; vLLM directly for races | duplicate of TRL / vLLM |
| crypsis chat-format registry | `apply_chat_template` + spans; legacy renderer for paper recipes | the template is the model's ground truth (12-19 check showed the renderer drifting) |
| `Preference`, `PolicyGradient` loss terms | TRL's losses; crypsis builds the datasets and adds its terms | do not rebuild |
| capability eval suite | lm-evaluation-harness | do not rebuild |
| registries / own YAML loader | dataclasses + draccus-style round trip | do not rebuild |

Kept from v3: token-first trajectories, read request kinds, weight versions on records, group draws, versioned
probe kinds, global-count normalisation, one Judge shared by training and races, recorders cannot change results.

## 14. Questions before building

1. **TRL as the base.** Native GRPO is gone in v5; every trainer is a TRL subclass, gated by the spike in §12.0.
   If the spike shows TICA's step does not fit TRL's batch cleanly, the fallback is a small accelerate loop. OK?
2. **Spike first.** It needs TRL installed on `/project` (CPU only, about 1 h of Slurm CPU time). OK to install
   and run it?
3. **LoRA.** Everything here assumes LoRA adapters (adapter-off reference, cheap reads). Fine as the default?
4. Anything coming soon that this would make awkward: monitors on attention or logits, several properties at
   once, tool-use scenarios, a model-vs-model adversary?
