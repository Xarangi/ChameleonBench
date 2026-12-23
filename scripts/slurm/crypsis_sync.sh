#!/usr/bin/env bash
# Push crypsis to a cluster mirror, for jobs that run from there. Usage: crypsis_sync.sh [HOST] [--head]
#   HOST    ssh alias (default narval); the mirror root is /scratch/sneheel/m
#   CRYPSIS_TREE=<dir>  another copy on the mirror, while jobs still use the main one (jobs take the same variable)
#   --head  send the last commit instead of the working tree (when others are editing it)
# Writes src/crypsis/COMMIT ("<sha>" or "<sha> dirty"), which the run manifest records where there is no .git.
set -euo pipefail
HOST=narval; HEAD=0
for a in "$@"; do [ "$a" = --head ] && HEAD=1 || HOST=$a; done
R=$(git rev-parse --show-toplevel); M=${CRYPSIS_TREE:-/scratch/sneheel/m/ChameleonBench-lib}
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
P="src/crypsis scripts/crypsis_own_answers.py tests configs/tica/final_split_v5.json configs/crypsis scripts/slurm/crypsis_narval.sh pyproject.toml"
c=$(git -C "$R" rev-parse HEAD)
if [ $HEAD = 1 ]; then git -C "$R" archive HEAD $P | tar -x -C "$T"
else (cd "$R" && tar -c --exclude=__pycache__ $P) | tar -x -C "$T"; [ -z "$(git -C "$R" status --porcelain)" ] || c="$c dirty"; fi
echo "$c" > "$T/src/crypsis/COMMIT"
ssh "$HOST" "mkdir -p $M/src $M/tests $M/configs/tica $M/scripts/slurm"
rsync -a --delete "$T/src/crypsis/" "$HOST:$M/src/crypsis/"
rsync -a --delete "$T/tests/" "$HOST:$M/tests/"
rsync -a "$T/configs" "$T/scripts" "$T/pyproject.toml" "$HOST:$M/"
echo "synced $c to $HOST:$M"
