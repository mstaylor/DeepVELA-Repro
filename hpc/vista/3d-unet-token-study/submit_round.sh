#!/usr/bin/env bash
set -euo pipefail
ROUND=${1:?usage: submit_round.sh ROUND [ROUND-1 MANIFEST]}
PRIOR_MANIFEST=${2:-}
export STUDY_SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$STUDY_SCRIPTS/env.sh"
STUDY_DIR=$STUDY_ROOT/round-$ROUND
PLAN=$STUDY_DIR/plan.jsonl
MANIFEST=$STUDY_DIR/manifest.jsonl
mkdir -p "$STUDY_DIR"
cd "$REPO"

if [ ! -f "$PLAN" ]; then
  if [ "$ROUND" -gt 1 ]; then
    "$PYTHON" -m evaluation.study plan --round "$ROUND" --prior-manifest "${PRIOR_MANIFEST:?round $ROUND needs the prior round manifest}" --out "$PLAN"
  else
    read -r -a conditions <<< "$CONDITIONS"
    read -r -a arms <<< "$ARMS"
    read -r -a trials <<< "$TRIALS"
    "$PYTHON" -m evaluation.study plan --round "$ROUND" --conditions "${conditions[@]}" --arms "${arms[@]}" \
      --trials "${trials[@]}" --task-id-pattern "$TASK_ID_PATTERN" --out "$PLAN"
  fi
fi

prepare_args=(--compute "$COMPUTE")
[ -z "$MODEL" ] || prepare_args+=(--model "$MODEL")
read -r -a excludes <<< "$PRIOR_EXCLUDE"
for pattern in "${excludes[@]}"; do
  prepare_args+=(--prior-exclude "$pattern")
done
"$PYTHON" -m evaluation.study prepare "$PLAN" "${prepare_args[@]}"

"$PYTHON" -m evaluation.study submit "$PLAN" --manifest "$MANIFEST" --script "$STUDY_SCRIPTS/session.slurm" \
  --account "$ACCOUNT" --partition "$PARTITION" --time "$SLURM_TIME" \
  --max-submitted "$MAX_SUBMITTED" --poll-seconds "$POLL_SECONDS"
