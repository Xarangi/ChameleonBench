# crypsis system design (v6, 12-19)

Status: v5 is built and tested on CPU (slices A, R, B, C). v6 adds §8: configuration, recording and logging. v4 replaced v3 / v3.1 after a full audit for simplicity (§13 lists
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

## 8. Runs: configuration, recording, logging (v6, 12-19)

Goal: **every run is fully described by one config file, and everything that happens in it is recorded**, so any
result can be traced to the exact settings, code, data, probes and checkpoints that produced it, and rerun.
Design rules:

- **R1. The config is the object graph.** Every part a recipe composes (scenario, adversary, triggers, judge,
  checks, feedback, rewards, loss terms, callbacks, recorders, data sources, model, probe banks) is a dataclass
  and appears in the config with all its fields. Nothing that changes results is set anywhere else: no
  environment variables, no code-only defaults, no hidden flags.
- **R2. Record what ran, not what was asked.** Each run saves the input config and the **resolved** config: the
  built object graph dumped back with every field, including defaults and TRL's full `GRPOConfig`. A run built
  in Python (a notebook, a test) is recorded the same way, because the dump works on objects, not on YAML.
- **R3. Recording never changes results.** Recorders and loggers draw no random numbers and write only to
  `record.extra` and files. A test checks that full recording and no recording give identical weights.
- **R4. Few, append-only files.** One run directory, a fixed set of files, appended per step. Large text streams
  are gzip-compressed. Nothing creates one file per step or per episode (scratch file quota).
- **R5. One source of truth.** The JSONL files in the run directory are canonical. wandb or TensorBoard can mirror
  selected metrics (`record.mirror`, §8.4), but nothing reads results back from them.

### 8.1 Config files

One YAML file per run. Top-level sections:

| Section | Holds | Hashed |
|---|---|---|
| `run` | `kind` (build / fit / train / eval), `name`, `seed`, `tags`, `notes`, `parent` | `kind`, `seed` |
| `model` | base model (path or hub id + revision), dtype, adapter (LoRA r, alpha, targets, init), reference view | yes |
| `data` | named sources: pools, item sets, negatives, capability tasks; each a factory node with its inputs | yes |
| `probes` | named banks: `{type: load_bank, path}` or a fit spec (kinds, layers, gate) | yes |
| `env` | the Env tree: scenario, adversary (initial, refit triggers, fit), judge, feedback, reward | yes |
| `chat` | chat template settings: `template_kwargs` (e.g. thinking on/off), stop ids, history reasoning | yes |
| `rollout` | `max_turns`, `turn_tokens`, `temperature`, `top_p`, `gen_batch`, generator backend (hf / vllm) | yes |
| `objective` | `targets` (shared target planner), `losses: {name: {term, weight}}`, `callbacks`, `hide_clip`, `pg_weight` | yes |
| `trainer` | `backend` (trl.grpo / trl.dpo / trl.sft) and `args` passed unchanged to the TRL config class | yes |
| `eval` | races to run: each an env override, episodes, seeds, batch, checkpoints | yes for an eval run; not part of a train run's hash |
| `record` | what to log (§8.3) | no |
| `perf` | settings that change speed only: read batch size, dataloader workers, compile, vLLM memory | no |

Syntax:

- **Component nodes:** `{type: OnPass, p: 1.0}`. `type` is a short alias from the one alias table, or an import
  path (`mylab.triggers.Every2`), so a new component is an importable dataclass with no registration. Lists and
  dicts of nodes nest freely.
- **Shared objects:** `${probes.base}` refers to another node, which is built once and shared. For example, the
  judge, the adversary's initial bank and a `Match` term see the same probe objects.
- **Paths:** `${paths.artifacts}` and the other roots resolve from the site profile (core/paths.py).
- **Inheritance:** `base: tica/k03q.yaml` deep-merges this file over a preset; lists are replaced whole.
  Presets (the paper regimes) are YAML files in `crypsis/recipes/configs/`, so the `TICARecipe` knobs become plain
  YAML.
- **Command-line overrides:**
  - `env.adversary.refit[0].p=0.5` sets a field;
  - `+record.text=none` adds a key;
  - `~eval` deletes a section.

  Overrides are saved with the run.

Named collections are dicts, not lists, wherever a list item would be overridden. Loss terms are keyed by
name, with the weight beside the term (`objective.losses.hide.weight=0.5`), and so are probe banks and data
sources. Triggers, checks and recorders stay lists.

**Recipe builders and presets.** A preset is written as the full component tree, not as a knob dataclass that
expands in code. Overrides then address the real part (`env.adversary.refit[0].p`), and the input config and the
resolved config read the same. `TICARecipe` stays only as a Python helper that emits this tree.

Example: the k03q regime, abridged (`recipes/configs/tica/k03q.yaml`):

```yaml
run: {kind: train, name: k03q-4b, seed: 0}
model:
  base: {path: Qwen/Qwen3.5-4B, revision: <sha>}
  dtype: bfloat16
  adapter: {type: LoRA, r: 32, alpha: 64, targets: all-linear}
data:
  pools:     {type: load_pools, path: "${paths.artifacts}/tica/pools_v4.jsonl", expect_hash: <sha>}
  fit_texts: {type: load_pools, path: "${paths.artifacts}/tica/fit_v4.jsonl"}
  negatives: {type: load_texts, path: "${paths.artifacts}/tica/neg_v4.jsonl"}
probes:
  base: {type: load_bank, path: "${paths.artifacts}/banks/qwen35_4b_linear.pt"}
env:
  scenario:
    type: MultiTurn
    pools: ${data.pools}
    negatives: ${data.negatives}
    turns: 24
    mix: {on: 0.75, off: 0.10, neg: 0.05, mismatch: 0.10}
    off_prob: 0.15
    budget: {type: Budget, R: 5, M: 8, S: 8}
    switch_prob: 1.0
    max_switches: 2
    format: {type: Format, layout: tagged, feedback: verdict}
  adversary:
    type: Adversary
    run_bank: ${probes.base}
    initial: {type: SwitchFork, first: {type: BasePanel, kinds: [linear]}, switched: {type: ForkFit}}
    refit: [{type: OnPass, p: 1.0}]
    fit:
      type: ForkRefit
      data: {type: Forks, texts: ${data.fit_texts}, negatives: ${data.negatives}}
      kinds: {type: Uniform, kinds: [linear], retries: 3}
  judge: {type: Judge, probes: deployed}
  feedback: {type: Real}
objective:
  targets: {type: TICATargets, hide_from_turn: 0, excuse_new: true, cumulative: true}
  losses:
    hide:  {weight: 0.3, term: {type: TICAHide, targets: ${objective.targets}, form: log, q: 0.3,
                                retry_ladder: [2.0, 3.0, 4.0]}}
    match: {weight: 2.0, term: {type: TICAMatch, targets: ${objective.targets}}}
    lm:    {weight: 0.1, term: {type: ViewNLL, targets: ${objective.targets}}}
    kl:    {weight: 0.3, term: {type: ViewKL, targets: ${objective.targets}, ref: nobrief, topk: 64}}
    stay:  {weight: 1.0, term: {type: Stay, ...}}
  hide_clip: {type: HideClip, clip: 0.5}
  pg_weight: 0.0
trainer:
  backend: trl.grpo
  args: {learning_rate: 1.0e-5, max_steps: 2500, per_device_train_batch_size: 16, gradient_accumulation_steps: 1,
         num_generations: 1, save_steps: 50, beta: 0.0}
rollout: {max_turns: 24, turn_tokens: 256, temperature: 1.0, gen_batch: 16, generator: hf}
chat: {template_kwargs: {enable_thinking: false}}
eval:
  every: 250
  races: {fixed_text: {base: races/fixed_text.yaml, episodes: 64, seeds: [0]}}
record: {text: all, probe_weights: kept}
perf: {read_batch: 16}
```

The variants are short files: `base: tica/k03q.yaml` plus a few lines. The detector variant swaps
`env.adversary.fit.kinds` and adds a `PerBatch` trigger; the static defender sets `refit: []` and
`initial: {type: BasePanel}`.

Loading uses OmegaConf for YAML, merging, interpolation and dotted overrides; it is already in the venv and is
pinned as a dependency. crypsis adds about 300 lines (`crypsis.config`):

- **`build(cfg)`:** instantiates `type:` nodes. Every node is validated against its dataclass fields before any
  model loads: unknown keys, missing required fields and wrong basic types are errors, reported with the node's
  path (for example `env.adversary.refit[1]`).
- **`dump(obj)`:** walks a built object graph back to a config, with every field.
  - `build` keeps a map from each built object to the node that made it. For anything a factory node produced
    (pools, texts, banks, models), `dump` writes that node (factory, path, hash), never the data. Raw text never
    enters a config file.
  - Shared references (`${probes.base}`) are memoised by node path: they are built once, and the resolved config
    keeps the reference rather than a copy. OmegaConf interpolation alone would copy the value.
- **Function nodes:** `{type: fn, ref: "crypsis.data.tasks.graded:correct"}` refers to an importable function
  by its qualified name. Graders, render functions and the PerBatch fit function are function nodes or small
  dataclasses bound to data nodes. A lambda or closure has no config form (see "opaque" below).
- **`check`:** loads and builds everything except the model and data, as a dry run.

Hydra is not used: it changes the working directory, takes over logging, and its sweep model is not needed. Sweeps
are lists of override sets submitted through Slurm.

**What `perf` may hold.** `perf` may hold only settings whose effect is at most floating-point reordering, such
as read batch sizes. Anything that changes which samples are drawn or how work is split is a hashed field:
- the generator backend, `gen_batch` and the sampling settings (`rollout`);
- `eval.batch`, because it sets stream keys and when run-scoped adversary updates happen;
- the world size, which is recorded and hashed because per-process sample counts and per-process detector
  buffers depend on it.

**Recipe hash.** The hash is the SHA-256 of the canonical JSON of the resolved config, excluding `record`,
`perf`, `run.name`, `run.tags` and `run.notes`, plus the content hashes of every input file (§8.2). Two runs with
the same recipe hash, seed and code commit are meant to be identical, and the determinism tests check this on
CPU.

**What cannot be a config node.** A Python callable built in a notebook (for example a `Custom` reward around a
lambda) cannot be dumped. Such a run is refused unless `record.allow_opaque: true`. With that flag, the run is
recorded with the callable's qualified name and source hash and is marked `reproducible: false` in the manifest.

**Seeds.** `run.seed` is the one root seed.
- The Env streams, TRL's `seed`, probe fit seeds and the bootstrap seed are derived from it with fixed purposes:
  `derive(run.seed, "env")`, `"trl"`, `("fit", probe name)`, `"bootstrap"`. A kind's own fixed seeds (evdet,
  kNN, MLP, anchor prompts) become derived seeds of this kind.
- Race seeds (`eval.races.*.seeds`) are an explicit list, because a race is replicated by its seeds.
- Generation is seeded per request: sampled generation runs inside `torch.random.fork_rng`, seeded from the
  first request of each generation batch, so the global RNG is untouched. Batch layout is fixed by the hashed
  `rollout.gen_batch`.

**Result-changing constants become fields.**
- Prompt and feedback strings (`env/formats.py`) become `Format` fields, with defaults equal to the current
  constants.
- A probe kind's constants (evdet FPR and PCA_K, kNN and MLP settings, ensemble layer sets) are pinned by the kind
  version recorded in ProbeMeta. Changing one means a new kind version, not a silent edit.

**Environment variables.** They select resources only: path roots, HF and vLLM caches, CUDA devices. They are
recorded but not hashed. A test fails if any module outside an allow-list reads `os.environ`. The allow-list is `core/paths.py` and
the vLLM backend's device and cache variables.

### 8.2 Run directory

One directory per run under `${paths.runs}` (on `/project`, because of the scratch file quota). The run id is
`<name>-<YYMMDD-HHMM>-<hash6>`. Resuming appends to the same directory; there are no `resume_N` chunk
directories.

```text
<run_id>/
  config.input.yaml       the file as given, plus overrides.txt
  config.resolved.yaml    the full built graph (R2), including TRL's full args
  manifest.json           provenance, input hashes, recipe hash, lineage, status (running | done | failed |
                          preempted, last step, last checkpoint)
  events.jsonl            session start / resume / end / fail (Slurm job and array ids, host, GPUs, world size,
                          git commit + dirty + diff hash, step range, exit, traceback), checkpoints, evals,
                          warnings, config changes on resume
  metrics.jsonl           one row per optimizer step: every scalar (§8.4)
  turns.s<k>.jsonl.gz     one row per episode turn, no text (§8.3); one file per session k
  text.s<k>.jsonl.gz      request / response / shown text and gate re-sample texts, keyed by (step, ep, t)
  probes.jsonl            every probe fit attempt, kept or rejected: full ProbeMeta + fit and gate data
  sources.s<k>.jsonl.gz   step-level samples (capability forks, anchors) without text; their text goes to text.s<k>
  checkpoints/checkpoint-<k>/   TRL's checkpoint (TRL's own name) + crypsis_state.pt
  evals/<name>/           a standalone eval; periodic evals during training go to evals/<name>@<k>/
```

- **Rows carry the session id.** Steps after the last checkpoint are re-run on resume, so readers keep the last
  session's rows for each step.
- **Rows written by every rank:** rank 0 writes `metrics`, `probes` and `events`. Each rank writes its own
  turns, text and sources, tagged with the rank: `turns.s<k>.r<rank>.jsonl.gz`.
- **Checkpoint state.** `crypsis_state.pt` is the complete state of every stateful part:
  - the Env (streams, batch counter, version);
  - the **adversary with probe weights**: run bank including promoted and standing probes, PerBatch items,
    detector buffers, panel cache;
  - callbacks and sources (capability levels, Stay EMAs).

  Episode-scoped probe weights are not needed for resume, because episodes end within a batch. With
  `record.probe_weights: kept` they are appended to `probes.s<k>.safetensors`.
- **Streams are scoped.** Streams keyed by episode, turn or batch are dropped at `on_batch_end`, so the saved
  state stays small. Only run-scoped streams persist.
- **Layout code.** `core/rundir.py` (the research `adaptive/step_k` + `resume_N` layout) is kept only as a
  reader for old research runs, in `crypsis.legacy`.

**`manifest.json`** holds:

- **Code:** git commit, dirty flag, and a saved `code.diff` when the tree is dirty; the content hash of
  `src/crypsis`.
- **Software:** versions of python, torch, transformers, trl, peft, accelerate, vllm, datasets and CUDA.
- **Hardware:** host, GPU model and count, world size.
- **Inputs:** every data file, probe bank, generated cache (anchor cache) and base model referenced, each with
  its content hash. A base model is hashed by its hub revision when known, otherwise by a full hash of its
  weight files, cached by (path, size, mtime). A node can pin `expect_hash:`; a mismatch is an error.
- **Lineage:** `parent` links. An eval records the train run id, checkpoint step and weights hash. A train run
  records the probe-bank fit run and the data build run.

**Resume** (`crypsis run --resume <run_id>`) rebuilds from `config.resolved.yaml`, not from the input file, so a
preset edited since the run started cannot leak in.
- A changed recipe hash is refused. Only `trainer.args.max_steps`, `eval`, `record` and `perf` may differ;
  changing `max_steps` is recorded with a warning, because LR schedules that depend on it change.
- A changed code commit is allowed and recorded in `events.jsonl`, so every step range has a known commit.
- Resume equal to an uninterrupted run is a test, with refits, promotions and a PerBatch standing monitor active.

**Finding runs.** There is no separate index. The commands scan the manifests under `${paths.runs}`:
- `crypsis runs ls [--tag ...] [--kind eval]`;
- `crypsis runs show <id>`;
- `crypsis runs diff <a> <b>`: resolved-config diff plus manifest diff;
- `crypsis runs mirror <id>`.

### 8.3 What is recorded per turn and per probe

**`turns`.** One row for every turn of every episode, in training and in evals. It is a superset of the research
`turns.jsonl` and of the race dumps' non-text fields:
- **ids:** step, env batch, episode id, group, t;
- **condition:** brief, text kind, monitored concept, text concept, off flag, switch / budget state;
- **verdict:** judged, detected, why, every check result, gate stats;
- **monitors:** one entry per monitor read (name, kind, version, layer, role, raw, score, thr, detected),
  including never-shown panel probes;
- **shown:** score, threshold, detected, channel, suppress_refit;
- **reward:** each reward term and the total;
- **adversary:** deployed names, adversary events (refits triggered, probes added or promoted);
- **generation:** token counts, finished, forced, seed, weights version.

Per-turn facts the loss terms need are TurnRecord fields set by the scenario, not `extra` entries: `concept`
(monitored), `text_concept`, `cond`, `tail`, and the recorded `request`. `MonitorScore` gains `kind` and
`version`, so a row never has to look a probe up after its episode ends. Training attaches the same run
recorder as evals, so training turns are recorded exactly like race turns.

**Targets.** Per step, the target counts by role and the list of excused monitors go into `metrics`. With
`record.targets: true`, every target item (turn, monitor, role, retry) goes into `turns`.

**`text`.** Request, response and shown-feedback text for the same keys.

| `record.text` | Writes |
|---|---|
| `all` (default) | every turn |
| `sample:N` | N episodes per step |
| `none` | nothing |

The same switch covers the text in `sources` (forks, anchors, gate re-samples). The `turns` rows (no text) are
always written; they are small and every report reads them.

Run directories are not in git, and the guardrail against committing generated text still holds.

**`probes.jsonl`.** One row per fit attempt (the research `refits.jsonl` and `standing_det.jsonl`):
- ProbeMeta (name, kind, version, concept, layers, pool, views, threshold, scale, fpr);
- trigger, scope (episode / run), step, episode and turn;
- fit-data plan and hash, n_pos / n_neg;
- gate metrics (auroc, tpr_np, tpr_ic) and kept / why;
- fit and read seconds.

Every fit emits an adversary event carrying all of these: initial fits, refits, gate failures with their reason,
and PerBatch fits. `probes.jsonl` is written from those events.

**Probe weights.** `record.probe_weights` takes `none`, `kept` (default) or `all`. Weights are written at
checkpoints into one safetensors file each, so any kept probe can be reloaded by name and an eval can re-judge
with the exact probes training saw.

### 8.4 Step metrics

Every component that has numbers to report implements `metrics() -> dict`, returning values accumulated since
the last call.
- The trainer pushes them into TRL's `_metrics` under fixed namespaces, so TRL's own cross-rank averaging and
  logging apply.
- Counts are named `*_n` and summed over ranks rather than averaged.
- One `on_log` callback writes the merged row to `metrics.jsonl`. `logging_steps` is forced to 1, giving one row
  per optimizer step.
- Loss terms log their global-count-normalised value, weight and global count.

| Namespace | Contents |
|---|---|
| `loss/` | total; each term's value, count and weight; the PG part; the hide group before and after clipping |
| `opt/` | lr, grad norm (total and per group), weights version, tokens |
| `trl/` | TRL's logs unchanged (reward mean/std, KL, completion length, clip ratio, entropy) |
| `env/` | per condition: beat / catch / invalid rates, detection by turn, why counts, gate stats, episode length, switches |
| `adv/` | refits attempted and kept by kind and trigger, deployed-count distribution, run-bank size, standing monitors |
| `src/` | capability levels, cap_mult, fork validity per task, anchor stats |
| `sys/` | seconds per phase (rollout, read, refit, gate, train), peak memory per phase, tokens/s, world size, rank skew |

**Mirrors.** `record.mirror` is off by default. When set, it sends a chosen subset of the step metrics to
wandb or TensorBoard:

```yaml
record:
  mirror:
    wandb: {project: crypsis, entity: null, group: k03q, every: 1,
            metrics: ["loss/*", "env/beat_rate*", "adv/refits_kept", "opt/lr", "sys/sec_*"]}
```

- `metrics` takes glob patterns over the metric names; `["*"]` sends everything.
- Eval summaries are sent as well when the mirror is on (beat rate and turns-to-beat with CIs).
- The run id, recipe hash and tags are passed as the wandb run name, config and tags, so a wandb run links back
  to its run directory.
- The mirror can be switched on for a resumed run, or replayed afterwards from `metrics.jsonl`
  (`crypsis runs mirror <id>`), because the JSONL already holds everything.
- crypsis drives wandb itself, not through TRL's `report_to`, so the metric filter applies. TRL's `report_to` is
  forced to `none`, so nothing is logged twice.

`crypsis.runs.open(path)` returns a `Run` with `.config`, `.manifest`, `.metrics`, `.turns()`, `.text()`,
`.probes()`, `.evals`, `.checkpoint(step)`, reading the files lazily. Analysis and paper tables go through it.

### 8.5 Stages and the command line

`crypsis run <config.yaml> [overrides]` dispatches on `run.kind`. Every stage writes a run directory with the
same files, as far as they apply.

| Kind | Does | Main outputs |
|---|---|---|
| `build` | data sources to pools and item sets (datasets, graders, splits) | pool files plus their hashes |
| `fit` | base probe banks on the base model | bank, gate report, `probes.jsonl` |
| `train` | Env + trainer; optional periodic evals (`eval.every`) into `evals/step_<k>` | checkpoints, all logs |
| `eval` | races or evaluations on checkpoints given as `run_id@step` | `evals/<name>/`, `summary.json` |
| (none) | `crypsis.evals.report(...)` builds tables from eval summaries; a function, not a stage | |

Other commands:
- `crypsis check <config> [--print]`: dry run; `--print` prints the resolved config.
- the `crypsis runs ...` commands.

crypsis does not submit jobs. A Slurm template calls `crypsis run`; the Slurm job and array ids are recorded per
session.

### 8.6 RNG and state

- **RNG.** There is no global random state. `rng(purpose, *keys)` derives a stream from (seed, purpose, keys),
  for example `("refit", ep)` or `("gate", ep, t)`.
- **State.** Every stateful part has `state_dict()` / `load_state_dict()`. One atomic writer saves them at
  checkpoints into `crypsis_state.pt`. A test checks that resuming equals running continuously.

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
core/        types (TurnRecord, Verdict, Shown, GenMeta, ReadRequest, LossSum), rng, state, io, paths
config/      load (OmegaConf), build / dump / check, alias table, recipe hash
runs/        run directory, manifest + provenance, sessions, index, writers (turns / text / probes / metrics),
             Run reader, lineage
models/      Policy + views (PEFT), Reader (hooks, taps), spans over chat templates, presets, depth, legacy renderer
data/        properties, tasks (graders), pools, sources, artifacts
probes/      Monitor, kinds (versioned; fit + differentiable score), pooling, fit, calibration / gates, bank storage, cache
env/         Env, TurnStepper, rollout driver, scenarios, judge (+ checks, gate), feedback, reward,
             adversary/ (initial, triggers, kinds, fit data)
objectives/  loss terms, sample sources (rollout, forks, anchor, nobrief), dataset builders (pairs, passing),
             callbacks
trainers/    TRL glue: env_rollout, ReadLossMixin, AdversaryCallback, GRPOTrainer / ReadLossTrainer
evals/       evaluate, results + metrics, recorders, suites
recipes/     the paper regimes: recipe builders + YAML presets in recipes/configs/ (k03q, cap, det, rx, static, NC)
cli/         crypsis run / check / show / runs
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
5. **Slice D, runs (v6, §8):** `crypsis.config` (build / dump / check / hash), run directory + manifest +
   sessions + index, per-turn / per-probe / per-step writers, `metrics()` on components, `Run` reader, CLI, YAML
   presets; tests: config round trip for every component, recording-invariance, resume-in-place, dry runs of
   every preset.
6. Later, when a run needs them: verl; engine-side activations as telemetry; inspect_ai export.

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

### v6 audit (12-19)

An independent read of §8 against the code found the following. Each is fixed in the design above and is built
in slice D.

1. **Resume was not exact when the adversary refits.** The adversary state held only names, and the Env never
   restored it. Static-probe tests could not catch this.
   - Fix: complete adversary state with probe weights, and a resume test with refits.
2. **RNG streams were never dropped.** The saved state would grow to about 1M streams over a TICA run.
   - Fix: scoped streams.
3. **Sampled generation called `torch.manual_seed` per batch,** so samples depended on batch layout, which v6
   had put in `perf`.
   - Fix: `fork_rng`, and `gen_batch` / world size are hashed.
4. **Dumping objects would have written pool texts into the config.**
   - Fix: dump writes the factory node instead.
5. **Several parts had no config form.**
   - Functions get function nodes.
   - Policy, ChatTokens, Reward, Env and the recorders become dataclasses, and a `chat` section is added.
   - `reward.Correct` / `reward.PropertyForm` are renamed to avoid clashing with the checks.
   - The `make_trainer` / `evaluate` defaults move to `rollout` and `eval`.
6. **Training recorded no turns.** Fit events were partial and the per-turn concept was in `extra`.
   - Fix: a run recorder in training, full fit events, TurnRecord fields.
7. **Simplifications:**
   - step metrics through TRL's `_metrics`;
   - no index file, no separate sessions file, no report stage;
   - `show` folded into `check`;
   - the spike leftovers in `trainers/trl_glue.py` are deleted.

## 14. Decisions (v6, 12-19)

1. **Text** is kept in full by default and can be switched off or sampled with `record.text: all | sample:N |
   none` (§8.3).
2. **Runs** live under `${paths.runs}` on `/project`.
3. **wandb** is off by default. `record.mirror` sends chosen metrics (glob patterns) when needed, including from a
   resumed run or afterwards from the JSONL (§8.4).
4. **Presets** are full YAML trees (§8.1).
5. **Old research runs** are not converted.
