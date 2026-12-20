# crypsis: running and tracking experiments

This guide covers how to write a config, run it, and read what it recorded. The design is in
`crypsis-design.md` §8.

## 1. A run is one config file

```bash
crypsis check  my_run.yaml --print            # dry run: validates every node, prints the resolved config + hash
crypsis run    my_run.yaml [key=value ...]    # builds, records and runs (run.kind: fit | train | eval)
crypsis run    --resume <run dir> [perf.*=... record.*=... trainer.args.max_steps=N]
```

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

Overrides are saved with the run.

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
for t in run.turns(): ...                        # per-turn records (deduplicated across sessions)
probes = run.probe_weights()                     # name -> probe, to re-judge with the exact probes
```

```bash
crypsis runs ls --tag olmo        # runs under the runs root
crypsis runs show <run>           # status, lineage, sessions
crypsis runs diff <a> <b>         # what differs: resolved config + manifest
crypsis runs mirror <run> wandb.project=crypsis wandb.metrics='["loss/*","env/pass_rate*"]'
```

wandb is off by default. `record.mirror.wandb: {project, metrics: [glob, ...]}` sends the chosen metrics while
a run trains, and `crypsis runs mirror` replays them later from `metrics.jsonl`.
