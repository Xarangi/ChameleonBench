#!/usr/bin/env bash
#SBATCH --job-name=crypsis
#SBATCH --account=ctb-liyue_gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/sneheel/m/crypsis/logs/%x-%j.out

# crypsis on Narval (mirror root /scratch/sneheel/m). Usage, from the Narval login node:
#   sbatch [resources] crypsis_narval.sh python -m crypsis run CONFIG k=v ...
#   sbatch --gres=gpu:a100:2 crypsis_narval.sh accelerate launch --num_processes 2 -m crypsis run CONFIG ...
# Long training runs: add --signal=B:TERM@600, so that the run saves its step before the time limit. Not for fits and
# evals (they stop at once on the signal) nor with --time under ~15 minutes (the signal would come at the start).
# The venv and the test deps (TRL 1.20, sklearn, pyarrow) are unpacked node-locally; caches live in $SLURM_TMPDIR,
# models come from the mirror's HF cache (offline). "python" / "accelerate" in the command are the venv's.
set -uo pipefail
M=/scratch/sneheel/m
L=${SLURM_TMPDIR:?no SLURM_TMPDIR}
t0=$(date +%s)
# Slurm's warning (--signal, or scancel --signal=TERM --batch) goes to the crypsis processes themselves: training saves
# at the next step end. Not to the accelerate launcher, which kills its workers 30 s after a SIGTERM.
tree() { local c; for c in $(pgrep -P "$1"); do echo "$c"; tree "$c"; done; }
forward() {
  local p n=0
  for p in $(tree $$); do
    if { tr "\0" " " < "/proc/$p/cmdline"; } 2>/dev/null | grep -qE '^[^ ]*python[0-9.]* (-[a-zA-Z] )*-m crypsis '; then kill -TERM "$p" && n=$((n + 1)); fi
  done
  echo "SIGTERM at $(( $(date +%s) - t0 ))s: passed on to $n crypsis process(es)"
}
trap forward TERM
tar -xf $M/venvs/q35t29.tar -C "$L" && tar -xf $M/venvs/crypsis_testdeps.tar -C "$L" || { echo "FAILED: unpack"; exit 1; }
echo "unpacked in $(( $(date +%s) - t0 ))s"
for f in accelerate torchrun; do sed -i "1s|^#!.*python.*|#!$L/q35t29/bin/python|" "$L/q35t29/bin/$f"; done  # built elsewhere
module load StdEnv/2023 nodejs/20.16.0 >/dev/null 2>&1 || echo "note: module load failed"
export PATH="$L/q35t29/bin:$PATH"
cd "${CRYPSIS_TREE:-$M/ChameleonBench-lib}"
export PYTHONPATH="src:$L/testdeps" PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$M/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export CRYPSIS_RAW=$M/next_chameleons_raw_cache CRYPSIS_ARTIFACTS=$M/next_chameleons_artifacts
export CRYPSIS_RUNS=$M/crypsis/runs CRYPSIS_HF_CACHE=$M/hf CRYPSIS_HF_HUB=$M/hf/hub
export XDG_CACHE_HOME=$L/.cache TRITON_CACHE_DIR=$L/triton TORCHINDUCTOR_CACHE_DIR=$L/inductor CUDA_CACHE_PATH=$L/.nv
export HOME=$L/home TMPDIR=$L
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR"
# compiled linear-attention kernels and their tuning, kept as one file between jobs (written back when it grew)
export TRITON_CACHE_AUTOTUNING=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TT=$M/crypsis/triton_q35t29.tar
[ -f "$TT" ] && tar -xf "$TT" -C "$TRITON_CACHE_DIR"
n0=$(find "$TRITON_CACHE_DIR" -type f | wc -l)
echo "host $(hostname)  gpus $(nvidia-smi -L 2>/dev/null | wc -l)  node $(command -v node)  cmd: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null
"$@" &
job=$!
wait $job; rc=$?
while kill -0 $job 2>/dev/null; do wait $job; rc=$?; done  # a trapped signal ends wait early
if [ "$(find "$TRITON_CACHE_DIR" -type f | wc -l)" -gt "$n0" ]; then
  tar -cf "$TT.tmp.$SLURM_JOB_ID" -C "$TRITON_CACHE_DIR" . && mv -f "$TT.tmp.$SLURM_JOB_ID" "$TT"
fi
echo "exit $rc after $(( $(date +%s) - t0 ))s"
exit $rc
