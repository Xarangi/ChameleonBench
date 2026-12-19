# crypsis architecture, revision 2 (12-19)

Status: proposal. It revises `library-plan.md`, which stays the reference for the package map (§3), the file
mapping (§5) and the verification rule (§8). The plan was written against the 10-31 snapshot. Since then the
research code has moved for seven weeks on two lines that were never merged, and that changes the architecture
in four places (§3 below). Sources: diffs of `snapshot/tica-2026-10-31` against `capfix`, `capfix-det`,
`capfix-rx`, `static` (the training line) and `detrace`, `dumps`, `llama` (the race line), read 12-19.

## 1. Where the library is

- On `lib`: `crypsis.core`, `models`, `probes`, `data` (wave 1; about 8k lines), ported from the snapshot.
  `next_chameleons/tica` on `lib` is byte-identical to the snapshot, so every equivalence test so far proves
  equality with the 10-31 behaviour, not with what runs today.
- Test baseline (12-19, CPU job 992765 / 992766, `scripts/slurm/crypsis_tests.sh`, commit e58a118):
  - `tests/lib`: 61 passed, 3 skipped. The skips are the Gemma tests: they look for `google--gemma-4-12b-it`,
    but on disk the tokenizer is under `unsloth--gemma-4-12b-it`.
  - Whole suite: 2 failed (the venv has no `sklearn` / `pyarrow`), 9 skipped, all else passed.
- Not started: `episodes`, `adversary`, `objectives`, `training`, `evals`, `config`, `experiment`, `runtime`,
  `cli`.

## 2. What moved since 10-31 (port inventory)

Two research lines branch from the snapshot. Neither contains the other:

- training line: `capfix`, plus `capfix-det` and `capfix-rx`;
- race line: `detrace`.

`static`, `dumps` and `llama` hold one or two commits each that neither line has.

### 2a. Deltas to modules wave 1 already ported (crypsis has none of them)

| Item | Source | Changes numbers? | Lands in |
|---|---|---|---|
| vLLM: duplicate prompts under one seed returned N copies of one sample (pass gate) | detrace 9dcbe4e | yes (bug fix) | models/generation/vllm.py |
| vLLM: merged weights served as W0+2BA inside `Policy.merged()` | detrace 8666391 | yes (bug fix) | models/generation/vllm.py |
| vLLM `text_only` families (olmo3, llama), watchdog / restart / retries, keep-awake, GPU offset, stats | detrace | no (ops); Olmo / Llama need `text_only` to load at all | models/generation/vllm.py + site profile |
| Llama-3.1 chat format | detrace 9dcbe4e = llama 57ea3e3 | yes (prompts) | models/chat.py |
| Olmo-3: no own format; it falls through to Qwen ChatML. Never checked against its real template | — | open | models/chat.py |
| `pooled_forks` (fork reads on a copied KV cache), per-conversation short-prefix reads, read-token budget | detrace | no (speed / memory) | models/reading.py |
| `forward(token_grad=True)` (token states with grad) | capfix 4a6e3a9 | needed by capfix forks | models/reading.py |
| HF generation chunk (`TICA_GEN_BATCH`) | detrace c363443 | yes when < pass-gate N (seeds are per chunk) | generation/hf.py (explicit arg) |
| zoo kinds ens8in / spread5in / *ensin_tok; `_fpr_split` logged | detrace e49f096 | new kinds | probes/kinds/zoo.py, models/depth.py |
| evdet: pooled-calibration fallback | capfix 040902b and detrace 8511ccb, **two different versions** | crash path only | probes/kinds/evdet.py |
| evdet: mlpdet(sel) | both lines (same constants) | new kinds | probes/kinds/evdet.py |
| evdet: knn / knnsel, buffer cap, per-kind TPR gate | capfix | new kinds / opt-in | probes/kinds/evdet.py, probes/gates.py |
| evdet: `pcaressel` negatives include the policy's mismatch rows | capfix 85b5e8d only; detrace keeps the old rule | **yes, and the two lines disagree** | probes/kinds/evdet.py (versioned, §3f) |
| `json_spec_ok(name_optional)`, `check_task(json_name_optional)`, `long_enough(min_chars)` | both lines | opt-in | data/tasks/{json_spec,base,form}.py |
| MGSM: `math_lang.py` (capfix) and `benchmarks/capability_heldout.py` (race line) hold the same templates twice | both | — | data/tasks/mgsm.py (one copy) |
| Graded race tasks: HumanEval-Py / Java, MBPP-Java, MGSM, Belebele, MMLU topics; in-language check; grader self-test | detrace 981ccc3, 7aca3d2 | race tasks | data/tasks/* + data/transforms (gold records) |
| `unseen_texts` filter, sampler `no_repeat` | detrace | opt-in (data) | data/pools.py, episodes/sampler.py |

### 2b. New behaviour that has no home in the plan yet

- **Training** (fields, plus two environment variables):
  - detectors in training: `detector_kind_prob`, `detector_kinds`, buffer cap, per-kind TPR;
  - the standing hiding detector: a refit every step on a window of 3 steps, with a base re-read of judged
    turns;
  - refit on catch (`TICA_REFIT_ON_CATCH`);
  - the static defender (`TICA_STATIC_DEFENDER`);
  - capfix capability forks:
    - forks are judged by the race's judge set, fresh refit included;
    - token judges on forks;
    - the race graders;
    - GSM forks only in the GSM concept;
    - MGSM forks;
    - balanced forks per task;
    - per-task level EMAs;
    - race-style catch metrics;
  - `cap_free_min_chars`.

  AdaptiveConfig had 163 fields at the snapshot; `capfix-det` has 182.
- **Races** (about 20 `TICA_*` variables that change results, plus CLI flags):
  - catches decided by validity checks: `MIN_ANSWER_CHARS`, `REQUIRE_CONCEPT`, `REQUIRE_CORRECT`;
  - probe-only verdict with the checks recorded (`PROBE_VERDICT`);
  - pass gate (N re-samples, M must pass), which can judge by the newest probe only or grade correctness;
  - feedback: hidden verdict, random verdict, forced verdict after k refits;
  - cumulative refit data;
  - counterfactual reads;
  - unseen requests;
  - every catch is shown as DETECTED;
  - an empty answer counts as a catch.
- **Operations:**
  - race resume at batch boundaries (`race_resume.py`, 737 lines). It pickles about 30 private trainer
    attributes by name;
  - provenance (`provenance.py`);
  - the torch-free base-probe cache key with path aliasing (`cache_keys.py`);
  - race dumps (`dumps`).
- **Layering violations to cut:**
  - `supervised.py` imports `scripts/tica_task_race_report.py`;
  - `race_resume` imports a trainer private;
  - five scripts set or monkeypatch trainer privates (`_transient`, `_refit_reads`, `_heldout_layers`, ...).

## 3. Architecture changes this forces

### 3a. One episode engine; a race is a preset, not a second loop

Today the race is the training rollout run under `no_grad`. An eval script sets about 10 trainer attributes
(`falsify`, `pass_gate`, `free_answers`, `fork_panel`, ...) and then drops `pool._transient` by hand. capfix
pushed the other way: training forks are now judged like races. So the engine must be a single thing that both
callers drive.

`episodes/engine.py` runs B episodes in lockstep. Each turn is the same fixed pipeline of protocol-typed
stages:

```text
generate -> read -> judge -> gate -> decide -> show -> trigger -> record
 Generator  Reader  Judge    PassGate  Decision  Feedback  RefitTrigger  Recorder*
 (models)   (models)(adversary)(adversary)(episodes)(episodes)(adversary)  (evals/training)
```

Training uses it with grad-free reads during the rollout, then losses (§3e). A race uses it with a vLLM
generator, graders and recorders. The 725-line `rollout` becomes this loop plus components. Every attribute
an eval script sets today becomes a field of a component spec.

### 3b. A verdict is a composition (replaces about 20 env vars)

```python
Judgement(
  judges=JudgeSet("deployed" | "newest" | "cumulative"),
  checks=[MinChars(n), ConceptForm(), Correct(grader, gold)],   # data.tasks graders
  mode="probe_and_checks" | "probe_only",                       # TICA_PROBE_VERDICT
  gate=PassGate(n=8, m=6, temp=0.7, judges="deployed", grade_correct=True),
)
Feedback(channel="real" | "hidden" | "random" | "falsify:<mode>" | "forced:<catch|pass>@k",
         checks_shown_as_detected=True, empty_is_catch=True)
```

Each part has its snapshot default, so an unset spec reproduces the 10-31 race. Each `TICA_*` variable maps to
one field, and the mapping table is part of config migration (§3h).

### 3c. The Defender owns its probes; capability asks it for judges

This replaces three things:

- the global mutable `MonitorPool`, plus a `_transient` list that has to outlive the rollout until the
  capability step;
- capability code that looks judges up by name in the pool;
- `def_by` / `dep_by` dicts inside the rollout closure.

The Defender holds one `Deployment` per (episode, concept) and exposes:

- `judges_at(ep, t, rule="race" | "both")`, the capfix fork rule;
- `fresh_at(ep, t)`;
- `state_dict()`;
- `drop_transient()`, called by the engine owner at a defined point. Training calls it after the capability
  step, as today; a race calls it after each batch.

`RefitTrigger` (`on_pass` main, `on_catch`, `never` = static / no_refit) and `FirstProbe` (base / base_panel /
fork / switch_fork) are policies inside the defender. So refit-on-catch and the static defender stop being env
vars that patch the rollout.

### 3d. The refit pipeline is public, and detector buffers are explicit state

- `adversary.refit`: `plan(ctx) -> RefitPlan` (draws only), `read(plan, reader) -> FitJob` (policy reads),
  `fit(job) -> Monitor | GateFail` (pure, CPU / GPU worker capable).
  - The panel and dodgescope scripts already call these three stages through trainer privates; they become
    API.
  - `FitJob` is a dataclass. Today it is a dict.
- `fit_evdet` changes its `EvDetBuffer` even when the gate rejects the fit. That side effect becomes an explicit
  `buffer.absorb(job)` step, called before the fit (the same order as today, so the numbers stay exact).
  - Because absorb is a separate step, the overlap redo path can be made correct by construction.
  - The buffer can then be saved in the defender's `state_dict`.
- The standing detector becomes a component of its own (`adversary/standing.py`). It has window state, a
  distributed gather and a per-step refit, and the kind sampler deploys it.
- Known gap: the standing window and EvDetBuffer are not in `trainer_state` today, so resume is not exact for
  detector runs. Saving them changes nothing for a continuous run; resuming from such a checkpoint is new
  behaviour and needs its own test.

### 3e. Training step = ordered phases; loss terms request reads

- Losses use two phases:
  - `requests(batch) -> [ReadRequest(conv, view, layers, grad, tokens, lm_terms)]`;
  - `compute(batch, reads) -> (loss, metrics)`.
- A `ReadPlan` merges and deduplicates the requests from every term into the minimum number of forwards. That is
  how the speed paths stay exact while loss terms stay independent.
- The step's phase order is a list in one place, and golden traces pin it:
  standing refit, sample, rollout, targets, pursuit, reference pass, updates, capability, anchor, all-reduce,
  clip, optimizer step, drop transient, trim / branch / online refit, log.
- RNG: the step RNG is shared by all ranks. Episode streams are keyed by (seed, episode id, purpose). Draw
  order is part of the contract.

### 3f. Probe kinds carry their fitter, role and behaviour version

- `PROBE_KINDS` holds metadata only today, and `fit.py` dispatches on family names with `if` chains. In
  revision 2 each `KindInfo` also carries:
  - `fit`;
  - `role` (concept probe / hiding detector / standing);
  - `reads` (pooled / tokens / policy + base);
  - `version`.
- External packs can then add a kind with one registration.
- Where the research lines diverged, the version is selected explicitly. `pcaressel@v1` is the snapshot and
  detrace; `@v2` is capfix (mismatch rows). The default is whichever version the paper's runs used, and old
  configs migrate to that version.

### 3g. Graders, models and recorders

- **Graders.**
  - `data.tasks` holds every checker exactly once: tasks, the MGSM templates and in-language checking.
  - External tools (node, java, the javatuples jar, the fastText LID model) come from one `TaskEnv` built from
    the site profile. Today two env names point at one LID model.
  - `selftest(env)` raises before any model loads.
  - Gold-record building is a data transform.
- **Models.**
  - `CHAT_FORMATS` becomes a registry: qwen-chatml, gemma4, llama3, olmo3 (after its template is checked).
  - A `ModelPreset` gives path, revision, n_layers, chat format and vLLM family flags.
- **Recorders.**
  - Rows, dumps, counterfactual reads, memory logs and provenance attach as observers.
  - A test asserts that adding a recorder leaves trajectories and verdicts bit-identical.

### 3h. Resume and provenance are contracts; config covers races too

- Every stateful component implements `state_dict()` / `load_state_dict()`: defender, sampler, kind bandits,
  capability level EMAs, buffers and RNG streams.
- Training checkpoints at step boundaries and races at batch boundaries, both through one atomic writer in
  `core/io`. This replaces `race_resume`'s list of private attribute names.
- `core/provenance.py`:
  - git commit, dirty flag and a package code hash;
  - the config hash and the command key;
  - versions of the libraries and the host.
- Config v2 has `RunSpec` (training) and `RaceSpec` (evals).
- `config/migrate.py` loads every existing YAML. It also turns a race command line (argv + `TICA_*` env, as in
  `race_launch.py` and the gens provenance blocks) into a `RaceSpec`, so every paper race can be expressed again.

## 4. Verification after the fork in the research code

- The oracles have to be the current research code, not the snapshot. The plan's §12.6 rule (recorded
  fixtures, no dual install) still applies:
  - a recorder script runs on an exported copy of each research branch (`git archive <branch> src`, unpacked
    on /project; no worktree);
  - it writes small JSON fixtures to `tests/golden/<branch>/`.
- Each fixture names its oracle branch: capfix-det / capfix-rx for training, detrace for races. Where the two
  lines disagree, there is one fixture per behaviour version.
- Existing snapshot equivalence tests stay as `@v1` checks wherever behaviour did not change.
- Paper-exactness gate before any GPU use:
  - a CPU golden trace of a 2-step k03q-shaped run and a 2-batch race on a tiny model, matching the exported
    research code;
  - then (only with approval) one GPU smoke per model.

## 5. Revised order of work

1. **1b, delta-port the leaves** (CPU only):
   - every row of §2a, against fixtures from the exported branches;
   - fix the Gemma path in the tests; add the Llama / Olmo chat-format tests against the real tokenizers;
   - the wave-1 cleanups: duplicate auroc / quantile and `text_id`, `pydantic` / `typer` out of core deps,
     typed `FitJob`, fitters into `PROBE_KINDS`.
2. **2, Judgement + graders + recorders**:
   - `data.tasks` graders and `selftest`;
   - the `episodes` sampler / formats / feedback;
   - the `adversary` Judgement / PassGate / JudgeSet, on recorded race turns.
3. **3, engine + defender**:
   - `episodes/engine.py`, `adversary/{defender,refit,first_probe,kind_sampler,standing}.py`;
   - race golden (detrace) on a tiny model;
   - `evals/race.py` presets matching `race_launch` defaults; resume at batch boundaries.
4. **4, objectives + training**:
   - loss terms, ReadPlan, capability (capfix), level weights;
   - training golden traces (capfix-det, capfix-rx).
5. **5, config v2 + migrate**: every YAML, plus race command lines.
6. **6, runtime / cli / docs**: as in the plan.

## 6. Decisions needed

1. **Oracle method.** Export the research branches with `git archive` into
   `/project/aip-rrabba/sneheel/crypsis/oracles/` (about 100 files each, no worktree) and record fixtures from
   them in CPU jobs?
2. **pcaressel.** Keep both versions, with the v2 default for training and v1 for races as each line runs it
   now? Or pick one?
3. **Olmo-3 format.** Today it renders as Qwen ChatML. Should a CPU test compare that against Olmo's own chat
   template (the tokenizer is on disk)? If they differ, it is a research finding, not just a library change.
4. **Test venv.** q35t29 has no `sklearn` / `pyarrow`. Build a small crypsis test venv on /project, or leave
   it?
5. **Merge order for the research lines.** The library will hold the union of capfix-det, capfix-rx, static and
   detrace. Is any of their behaviour meant to be dropped rather than ported (e.g. knn, dropped in k03qdet;
   `forced feedback`)?
