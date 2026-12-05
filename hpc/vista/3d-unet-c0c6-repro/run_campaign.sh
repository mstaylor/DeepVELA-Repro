#!/usr/bin/env bash
set -euo pipefail
export STUDY_SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$STUDY_SCRIPTS/env.sh"
[ -f "$EXP_REPO/docs/local-preferences.local.md" ] || { echo "run setup.slurm first" >&2; exit 2; }
cd "$REPO"
log() { echo "$(date '+%F %T') $*"; }
read -r -a conditions <<< "$CONDITIONS"
read -r -a arms <<< "$ARMS"
IFS=, read -r -a stages <<< "$TRIAL_STAGES"

run_stage() {
  local version=$1 round=$2 trials=$3
  local dir=$PLANS_ROOT/$version/trials-${trials// /-}
  local plan=$dir/plan.jsonl manifest=$dir/manifest.jsonl state status wait attempt
  read -r -a trial_list <<< "$trials"
  mkdir -p "$dir"
  [ -f "$plan" ] || "$STUDY_PYTHON" -m evaluation.campaign plan --version "$version" --round "$round" \
    --conditions "${conditions[@]}" --arms "${arms[@]}" --trials "${trial_list[@]}" --out "$plan"
  for attempt in $(seq "$MAX_REOPENS"); do
    log "$version trials $trials attempt $attempt: preparing"
    srun --account="$ACCOUNT" --partition="$PREPARE_PARTITION" --time="$PREPARE_TIME" --nodes=1 --ntasks=1 \
      --job-name=c0c6-prepare \
      "$STUDY_PYTHON" -m evaluation.campaign prepare "$plan" --experiments-repo "$EXP_REPO" --python "$HARNESS_PYTHON" \
      --profile "$PROFILE_ID" --compute "$COMPUTE" --model "$MODEL" --effort "$EFFORT"
    log "$version trials $trials: pool job on $PARTITION, waiting for it to end"
    (cd "$STUDY_SCRIPTS" && sbatch --wait --account="$ACCOUNT" --partition="$PARTITION" --time="$POOL_TIME" \
      --export=ALL,STUDY_SCRIPTS="$STUDY_SCRIPTS",PLAN="$plan",MANIFEST="$manifest" pool.slurm) \
      || log "$version trials $trials: pool job ended non-zero"
    while :; do
      status=$("$STUDY_PYTHON" -m evaluation.study reopen "$plan" --manifest "$manifest" \
        --margin-seconds "$USAGE_RESET_MARGIN_SECONDS" --fallback-seconds "$USAGE_FALLBACK_SECONDS")
      state=$("$STUDY_PYTHON" -c 'import json, sys; print(json.loads(sys.argv[1])["state"])' "$status")
      [ "$state" = pending ] || break
      if [ -z "$(squeue -h -u "$USER" -n c0c6-pool -o %i)" ]; then
        log "$version trials $trials: a started session has no session.json and no pool job is left, inspect it"
        return 1
      fi
      sleep "$POLL_SECONDS"
    done
    log "$version trials $trials: $status"
    case $state in
      done) return 0 ;;
      unsubmitted) continue ;;
    esac
    wait=$("$STUDY_PYTHON" -c 'import json, sys; print(int(json.loads(sys.argv[1])["retry_in_seconds"]))' "$status")
    log "$version trials $trials: usage limit, retrying in $wait s"
    sleep "$wait"
  done
  log "$version trials $trials: still limited after $MAX_REOPENS attempts"
  return 1
}

round=$((${FIRST_ROUND:-1} - 1))
for version in $VERSIONS; do
  round=$((round + 1))
  for trials in "${stages[@]}"; do
    run_stage "$version" "$round" "$trials"
  done
done
log "versions $VERSIONS done"
