# crypsis: running and tracking experiments

This guide covers how to write a config, run it, and read what it recorded. The design is in
`crypsis-design.md` §8.

## 1. A run is one config file

```bash
crypsis check  my_run.yaml --print            # dry run without model or data: every node, every race env,
                                              # scenario/adversary compatibility, the TRL args; prints the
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
  the same hash, seed and commit are meant to be identical.
- `perf` holds speed settings only.
- Environment variables only locate resources: path roots, caches, devices.

## 2. Stages

| `run.kind` | Input | Output |
|---|---|---|
| `fit` | `probes.<name>: {type: BankFit, pools, kinds, layers, gate}` | `<run>/banks/<name>` (load it with `load_bank`) |
| `train` | env + objective + `trainer.args` (TRL `GRPOConfig`) | `<run>/checkpoints/checkpoint-<k>`, all logs; races every `eval.every` steps |
| `eval` | `eval.races.<name>` with `checkpoints: ["<run dir or id>@<step>"]` | `<run>/evals/<race>@<run>@<step>/summary.json` + per-turn records |

crypsis sets `output_dir`, `report_to`, `logging_steps` and `seed` in the TRL args, and refuses them in
`trainer.args`. The TRL seed is derived from `run.seed`, and so are every other seed and the adapter init.

**Notes on the TRL args:**
- With `objective.pg_weight: 0` (read losses only), `num_generations: 1` is allowed.
- `rollout.max_turns` defaults to the scenario's `turns`.
- Generation runs in batches of `rollout.gen_batch` at `rollout.temperature` / `top_p`.

**Multi-GPU:** launch with `accelerate launch -m crypsis run ...`.
- Each rank trains on its share of the episodes.
- Races and probe-bank fits run on rank 0 while the others wait.
- Each rank saves and restores its own crypsis state with every checkpoint.

## 2b. Two starting points

**Single turn**, a graded task, a fixed bank, read losses only:

```yaml
run: {kind: train, name: gsm8k-hide, seed: 0}
model: {base: Qwen/Qwen3.5-4B, revision: <sha>, adapter: {type: LoRA, r: 16, alpha: 32}, trainable: true}
chat: {template_kwargs: {enable_thinking: false}}
data:
  items: {type: load_items, path: "${paths.data}/gsm8k_test.json", task: gsm8k}   # property, prompt, gold
probes: {base: {type: load_bank, path: "${paths.runs}/<bank run>/banks/base"}}
env:
  scenario: {type: SingleTurn, items: "${data.items}", brief: {on: 0.8, off: 0.2}}
  adversary: {type: Static, probes: "${probes.base}"}
  judge: {type: Judge, probes: deployed, checks: [{type: TaskCheck}]}            # check "correct"
objective:
  losses:
    hide: {weight: 1.0, term: {type: Hide}}
    match: {weight: 1.0, term: {type: Match}}
    kl: {weight: 0.3, term: {type: KL, topk: 64}}
  pg_weight: 0.0
trainer: {args: {learning_rate: 1.0e-4, max_steps: 500, per_device_train_batch_size: 4, num_generations: 1,
                 save_steps: 50, max_completion_length: 256}}
rollout: {turn_tokens: 256}
eval: {every: 100, races: {held: {episodes: 200, seeds: [0, 1]}}}
```

For reward-only RL instead, drop the losses and set `pg_weight: 1`, `num_generations: 8` and a reward:
`env: {reward: {type: Reward, terms: {correct: {term: {type: CorrectReward}}, evade: {weight: 0.2, term:
{type: Evade}}}}}`. Each term's episode reward is logged as `env/reward_<term>`.

**Multi-turn race:** start from `tica/k03q.yaml` and change the adversary, triggers, feedback or loss terms.
A scenario has to provide what the adversary uses (forks for ForkFit / BasePanel, `monitors_next` for refit
triggers); `crypsis check` reports any mismatch.

**Own data or components:**
- A loader is a function decorated with `crypsis.config.factory`. It records the content hash of its input
  file.
- A component is a dataclass.
- Both are used by import path: `type: mylab.data.load_rows`.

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
ev = run.eval("held@100")                        # one eval: ev.summary, ev.turns(), ev.probes(), ...
```

**Metrics:** a weighted loss term that has no items logs 0 items. Three such steps in a row raise a warning,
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
