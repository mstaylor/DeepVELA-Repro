#!/bin/bash
#SBATCH --job-name=c0c6-pool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --output=jobs/%x-%j.out
set -euo pipefail
export STUDY_SCRIPTS=${STUDY_SCRIPTS:-$SLURM_SUBMIT_DIR}
source "$STUDY_SCRIPTS/env.sh"
PLAN=${PLAN:?PLAN must name a prepared plan}
MANIFEST=${MANIFEST:?MANIFEST must name the round manifest}
IFS=: read -r hours minutes seconds <<< "$POOL_TIME"
budget=$(( 10#$hours * 3600 + 10#$minutes * 60 + 10#$seconds - POOL_MARGIN_SECONDS ))
session=$(( SESSION_CAP_SECONDS + SESSION_KILL_AFTER_SECONDS + POOL_FREEZE_SECONDS ))
echo "job=$SLURM_JOB_ID host=$(hostname) slots=$POOL_SLOTS budget=${budget}s session=${session}s plan=$PLAN"
nvidia-smi --query-gpu=name,memory.total --format=csv
cd "$REPO"
"$STUDY_PYTHON" -m evaluation.study pool "$PLAN" --manifest "$MANIFEST" --script "$STUDY_SCRIPTS/session.slurm" \
  --slots "$POOL_SLOTS" --poll-seconds "$POOL_POLL_SECONDS" --session-seconds "$session" --budget-seconds "$budget"
echo "pool done"
