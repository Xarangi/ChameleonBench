# ChameleonBench (TICA)

Activation-hiding experiments: TICA code in `src/next_chameleons/tica/`, run via
`scripts/tica.py --config <name> {train,eval,rounds,rl,adaptive,show,windows}` with
configs in `configs/tica/`. The library for new
experiments is `crypsis`, below.

The Neural-Chameleons paper-replication and synthetic smoke layers were removed from
this tree; find them on branch `archive/paper-replication` (full pre-prune state:
tag/branch `snapshot/tica-2026-10-31`).

## crypsis

A kit for training models against probes on their activations and measuring how well they evade them: probe fitting,
activation reads inside a training step, probes that are refitted during a conversation, single- and multi-turn
environments, and races between checkpoints and probes. A run is one YAML file. Supervised losses, GRPO (through TRL)
and mixtures of the two use the same environments.

```bash
pip install -e '.[ml,trl]'
export CRYPSIS_RAW=/data/raw CRYPSIS_RUNS=/data/runs
crypsis check examples/fit_bank.yaml             # dry run: no model, no data, no GPU
crypsis run   examples/fit_bank.yaml             # fit one linear probe per concept on the base model
crypsis run   examples/single_turn_grpo.yaml probes.base.path=<fit run dir>/banks/base
crypsis runs show <run>
```

| Start from | For |
|---|---|
| `examples/fit_bank.yaml` | fitting probes |
| `examples/single_turn_grpo.yaml`, `multi_turn_grpo.yaml` | RL with probe feedback |
| `examples/single_turn_supervised.yaml`, `multi_turn_reads.yaml` | losses on the activations themselves |
| `examples/mixed_grpo_reads.yaml`, `preference.yaml` | both together; preference pairs |
| `examples/eval_checkpoints.yaml` | racing checkpoints against probes |

The example data files and how to use your own task, probe, loss or scenario: [docs/crypsis-usage.md](docs/crypsis-usage.md).
Full-size configs that have been run, with their results: [configs/crypsis](configs/crypsis/README.md).

Test: `PYTHONPATH=src pytest -q`.
