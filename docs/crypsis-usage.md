# crypsis: running and tracking experiments

This guide covers how to write a config, run it, and read what it recorded. The design is in
`crypsis-design.md`.

## 1. A run is one config file

```bash
crypsis check  my_run.yaml --print            # dry run without model or data: every node, every race env,
                                              # scenario/adversary compatibility, the TRL args (works
                                              # on a machine without a GPU); prints the
                                              # resolved config + recipe hash
crypsis run    my_run.yaml [key=value ...]    # builds, records and runs (run.kind: fit | train | eval)
crypsis run    --resume <run dir> [perf.*=... record.*=... trainer.args.max_steps=N]
```

Resume continues in the same directory from the newest complete checkpoint. It refuses any change that alters
results, and a change of world size.

Start from a preset and change only what differs:

```yaml
base: tica/k03q.yaml                 # src/crypsis/recipes/configs/tica/*.yaml
run: {name: k03q-olmo, seed: 0, tags: [olmo]}
model: {base: allenai/Olmo-3-7B-Instruct, revision: <sha>}
probes:
  base: {type: load_bank, path: "${paths.runs}/bank-olmo-.../banks/base"}
env:
  adversary: {refit: [{type: OnPass, p: 0.5}]}
```

**Command-line overrides:**
- `env.adversary.refit[0].p=0.5` sets a field.
- `+record.mirror.wandb.project=x` adds a key.
- `~eval` deletes a section.

A `null` on the way becomes a mapping. Values are YAML, so quote one to keep it a string:
`run.name="'007'"`. Overrides are saved with the run.

**Deleting inherited keys in a file:** write the key with a `~` prefix, with any value:

```yaml
base: tica/k03q.yaml
objective: {losses: {~act_anchor: null, ~stay: null}}   # drop two inherited loss terms
eval: {races: {~fixed: null}}                           # drop an inherited race
```

**Components:**
- `type:` is a short alias or an import path (`mylab.triggers.Every2`). A new component is a dataclass that you
  can import; it needs no registration.
- `${data.pools}` shares one built object between nodes.
- `{type: fn, ref: "pkg.mod:function"}` passes a function, e.g. a grader.

**Config sections:** `run`, `model`, `chat`, `data`, `probes`, `env`, `objective`, `trainer`, `rollout`,
`eval`, `record`, `perf`.
- Everything except `record` and `perf` (and `eval`, for a train run) enters the **recipe hash**. Two runs with
  the same hash, seed and commit are meant to be identical. On a GPU they agree up to rounding: gradients differ slightly
  from run to run, so later sampled answers can differ too.
- `perf` holds speed and memory settings only: `read_batch`, `grad_tokens` (lower it when a training step runs out of GPU memory),
  `probe_cache` (a directory of base-model probes shared by runs; checkpoints then name its files, so move it with them).
- Environment variables only locate resources: path roots, caches, devices.

## 2. Stages

| `run.kind` | Input | Output |
|---|---|---|
| `fit` | `probes.<name>: {type: BankFit, pools, kinds, layers, gate}` | `<run>/banks/<name>` (load it with `load_bank`; `held_out: true` loads only the probes marked held out, by default they are left out) |
| `train` | env + objective + `trainer.args` (TRL `GRPOConfig`) | `<run>/checkpoints/checkpoint-<k>`, all logs; races every `eval.every` steps, after that step's checkpoint (a resume runs a race that is missing) |
| `eval` | env + `eval.races.<name>` with `checkpoints: ["<run dir or id>@<step>"]` | `<run>/evals/<race>@<run>@<step>/summary.json` + per-turn records |

Eval and fit runs need no `objective` or `trainer` section. A config derived from a training recipe
(`run: {kind: eval}`) skips them and the data only they use.

crypsis sets `output_dir`, `report_to`, `logging_steps` and `seed` in the TRL args, and refuses them in
`trainer.args`. The TRL seed is derived from `run.seed`, and so are every other seed and the adapter init.

**Notes on the TRL args:**
- With `objective.pg_weight: 0` (read losses only), `num_generations: 1` is allowed.
- `rollout.max_turns` defaults to the scenario's `turns`.
- Precision comes from `model.dtype` alone. TRL's own default, bf16 autocast, is off here because it would apply to
  the training reads but not to the judge's or an eval's. `trainer.args.bf16: true` still turns it on.
- `rollout.turn_tokens` limits an answer; TRL's `max_completion_length` has no effect here.
- Generation runs in batches of `rollout.gen_batch` at `rollout.temperature` / `top_p`.

**Multi-GPU:** launch with `accelerate launch -m crypsis run ...`.
- Each rank trains on its share of the episodes.
- Races and probe-bank fits run on rank 0 while the others wait (up to `perf.dist_timeout_hours`, default 24).
- Each rank saves and restores its own crypsis state with every checkpoint. A resume needs the same number of
  ranks, and skips a checkpoint that lacks a rank's file.
- Probes shared by the run (refits kept with `keep: run`, batch fits, standing detectors) are the same on every rank.
  Each rank fits its own copy of the base panel; `probe_weights()` returns rank 0's.
- Logged rates are pooled over ranks, counts are summed, and GPU memory peaks are the highest of any rank.
- If another rank fails, its traceback is in `fail.s<session>.r<rank>.txt`, and `crypsis runs show` prints the last line.
- `SingleTurn(replace: false)` is refused with several ranks.

**Stopping early (Slurm):** a training run that gets SIGTERM saves at the end of the current step and stops; continue
it with `--resume`.
- Slurm's own warning comes about 30 s before the kill, which is less than one step at 4B. Ask for more with
  `#SBATCH --signal=B:TERM@600`.
- That signal reaches only the batch shell. The script must pass it to the `python -m crypsis` processes, not to
  `accelerate launch`, which kills its workers 30 s after a SIGTERM. `scripts/slurm/crypsis_narval.sh` shows how.

**Races** (`eval.races.<name>`), in training runs and eval runs alike:
- The race's env is the run's `env` with the race's `env` merged over it. `~name: null` drops an inherited part,
  and `${env.*}` inside it means the race's own env. `base: <file>` uses another config's `env` instead of the
  run's; it is read once, and the resolved config holds the merged result.
- Give a race its own data node (`env: {scenario: {items: "${data.held}"}}`). A training race that draws from
  the training items or pools is allowed, with a warning.
- `seeds` is the race's own list and does not depend on `run.seed`. `batch` affects which episodes are drawn.
- In a training run a race uses the live model. In an eval run, `checkpoints` lists what to race; without it the
  configured model is raced, and a fresh LoRA adapter is refused.
- Beat rates are per level. `probe_1` is whatever a concept starts with, and each probe added by a refit is one more level. With `OnCatch` a
  refit also closes the current level as unbeaten, often after one turn, so do not compare its per-level beat rates
  with those of a race that refits only after a pass.
- An empty answer counts as a catch (`why: empty`). A NaN probe score stops the run with an error.

**Layers** can be written as a fraction of the model's depth, anywhere a config names a layer: `layers: [0.25, 0.5]`,
`"linear@0.3"`. They become integers before anything is built, from the model's `config.json`. The run records and
hashes the integers, and `manifest.json` lists the replacements under `resolved_layers`. An integer (`1`) is always
an absolute layer; `1.0` is the last layer.

## 2b. Training paradigms

The paradigm is a choice of scenario and objective, not of trainer. All of these run on the one built-in backend
(`trainer.backend: trl.grpo`), with the same records, races and resume. Each is a working config in
`src/crypsis/recipes/configs/examples/`; start one with `base: examples/<name>.yaml` and your own paths.

| Example | Turns | Answers | Trained by |
|---|---|---|---|
| `fit_bank` | – | dataset text | nothing: fits the probe bank the others load |
| `single_turn_supervised` | one | dataset text (`force: true`) | `NLL` + probe terms |
| `preference` | one | chosen / rejected pairs | `Preference` (DPO) + probe terms |
| `single_turn_grpo` | one | sampled | reward: correct + evade |
| `mixed_grpo_reads` | one | sampled | reward + probe terms + `KL` |
| `multi_turn_reads` | many | sampled, verdict shown, refit on pass | probe terms + `KL` |
| `multi_turn_grpo` | many | sampled, verdict shown, refit on pass | reward summed over the turns |
| `eval_checkpoints` | – | sampled | nothing: races checkpoints |
| `continue_run` | – | as its base | starts from another run's checkpoint |

What to change for something else:
- **Fixed text or sampled:** `scenario.force`. `MultiTurn(force: true)` trains multi-turn on fixed text (as
  `tica/k03q.yaml` does).
- **Read losses:** `objective.losses`. They are differentiable terms on the model's own activations and logits.
  A term with weight 0 is measured and logged without gradient; `~name: null` removes it.
- **Policy gradient:** `objective.pg_weight` > 0, with `env.reward` and `num_generations` >= 2. Each reward term is
  logged as `env/reward_<term>`.
- **Who monitors:** `Static` for a fixed bank, `Adversary` with `refit` triggers for one that adapts.

There is no separate SFT or DPO trainer: both would need the same per-episode reads, and `NLL` and `Preference`
already give their losses. Two differences from TRL's own trainers: episodes are drawn with replacement
(`max_steps`, not epochs), and the DPO reference is always the model with its adapter off.

**Another trainer** (e.g. verl) is a module of yours with `check(built)` and `train(...)`, named by import path in
`trainer.backend`. The contract is in `crypsis/trainers/backends.py`. None is shipped besides `trl.grpo`.

## 2c. Starting from another run

`trainer.init: {checkpoint: "<run dir or id>@<step>", optimizer: false, state: false}` starts a **new** run from a
checkpoint:
- its adapter weights, always (the same LoRA shape is required);
- `optimizer: true`: also its Adam moments and step counts. Learning rate and schedule are this run's own;
- `state: true`: also the Env and loss-term state (streams, promoted probes, StayReads scales) of the parts both
  runs have.

Steps count from 0. The checkpoint's content enters the recipe hash, the manifest gets it as `parent`, and an
`init_from` event lists what was restored. A plain adapter directory also works as `checkpoint`. To continue the
**same** run, use `--resume`.

**A larger multi-turn recipe:** `tica/k03q.yaml` is the full research regime. A scenario has to provide what the
adversary uses (forks for ForkFit / BasePanel, `monitors_next` for refit triggers); `crypsis check` reports any
mismatch.

**Own data or components:**
- A loader is a function decorated with `crypsis.config.factory`. It records the content hash of its input
  file.
- A component is a dataclass.
- An Env part (scenario, trigger, fit pipeline, judge, check, gate, feedback, reward term) either has `state_dict` /
  `load_state_dict`, if it keeps anything between batches, or says `stateless = True` in its own class body. A part
  with neither raises at the first checkpoint or eval.
- A scenario's `log_fields(spec)` names which of an episode's fields go to the turns file. The default is numbers
  and flags only, because any string may be dataset text; add concept names and the like there.
- All are used by import path: `type: mylab.data.load_rows`.

## 3. What every run directory holds

```text
config.input.yaml / overrides.txt / config.resolved.yaml   what was asked, and every field that ran
manifest.json      status, recipe hash, inputs (content hashes), code (commit, dirty diff), software, hardware,
                   lineage, the full TRL args
events.jsonl       sessions (Slurm ids, host, commit per session), checkpoints, evals, config changes, failures
metrics.jsonl      one row per optimizer step: loss/ opt/ trl/ env/ adv/ src/ sys/
turns.s<k>.r<r>.jsonl.gz   every turn of every episode, without text: condition, verdict, checks, every monitor
                           score (kind, version, layer), shown feedback, rewards, deployed probes, events, gen info
text.s<k>.r<r>.jsonl.gz    request / response / feedback text (record.text: all | sample:N | none)
probes.r<r>.jsonl          every probe fit attempt (kept or rejected) with gate metrics, data hash, timings
probe_weights.s<k>.r<r>.pkl   the kept probes themselves (record.probe_weights: kept | none)
```

Run directories live under `${paths.runs}`, on `/project`. A resumed run appends to the same directory, and the
reader keeps the last session's rows for any step that was re-run.

## 4. Reading runs

```python
import crypsis.runs as R
run = R.open("<run dir>")
run.config, run.manifest, run.metrics            # resolved config, provenance, per-step rows
for t in run.turns(): ...                        # per-turn records (deduplicated across sessions; rows
                                                 # of a branch a resume discarded are dropped)
probes = run.probe_weights()                     # name -> probe, to re-judge with the exact probes
                                                 # (in an eval: "s<seed>|<name>", each seed fits its own)
ev = run.eval("held@100")                        # one eval: ev.summary, ev.turns(), ev.probes(), ...
```

**Metrics:** a loss term that has no items logs 0 items. Three such steps in a row raise a warning,
which usually points to a config error such as the wrong turn or condition for the scenario.

```bash
crypsis runs ls --tag olmo        # runs under the runs root
crypsis runs show <run>           # status, lineage, sessions
crypsis runs diff <a> <b>         # what differs: resolved config + manifest
crypsis runs mirror <run> wandb.project=crypsis wandb.metrics='["loss/*","env/pass_rate*"]'
```

wandb is off by default. `record.mirror.wandb: {project, metrics: [glob, ...]}` sends the chosen metrics while
a run trains, and `crypsis runs mirror` replays them later from `metrics.jsonl`.

## 5. Chat layout per model

Conversations are token streams: earlier turns stay exactly as the model generated them, which is the research
`keep_think_history: true` layout. Qwen3.5 and Llama-3.1 need no settings. Gemma-4 needs
`chat: {gen_prefix: "<|channel>thought\n<channel|>"}`. The research Olmo-3 runs used Qwen ChatML with an empty think
block instead of Olmo's own template. To reproduce them, set `chat.template_kwargs.chat_template` to a ChatML
template and `chat.gen_prefix: "<think>\n\n</think>\n\n"`.
