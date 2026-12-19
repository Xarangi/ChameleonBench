#!/usr/bin/env bash
#SBATCH --job-name=crypsis-tests
#SBATCH --account=aip-rrabba
#SBATCH --partition=cpubase_bycore_b1
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=/project/aip-rrabba/sneheel/crypsis/logs/%x-%j.out

# CPU test run for the crypsis worktree. Usage: sbatch scripts/slurm/crypsis_tests.sh [pytest args...]
# Writes no bytecode or pytest cache into the (file-quota-limited) scratch tree.
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
PY_ENV="${CRYPSIS_VENV:-/scratch/s/sneheel/venvs/q35t29}"
cd "$REPO"
TESTDEPS="${CRYPSIS_TESTDEPS:-/project/aip-rrabba/sneheel/crypsis/testdeps}"  # sklearn / pyarrow / matplotlib, test-only
export PYTHONPATH="src:$TESTDEPS" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export HF_HOME=/project/aip-rrabba/sneheel/crypsis/hf_home
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
echo "commit $(git rev-parse --short HEAD)  host $(hostname)  args: ${*:-tests/lib}"
"$PY_ENV/bin/python" -m pytest -p no:cacheprovider -q -rfEs --durations=15 \
  --basetemp="$TMPDIR/pt" "${@:-tests/lib}"
