#!/usr/bin/env bash
set -euo pipefail
export STUDY_SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$STUDY_SCRIPTS/env.sh"
cd "$REPO"
log() { echo "$(date '+%F %T') $*"; }

wait_for_other_feeders() {
  while pgrep -u "$USER" -f "evaluation.study submit" > /dev/null; do sleep "$POLL_SECONDS"; done
}

for round in $ROUNDS; do
  prior=()
  [ "$round" -eq 1 ] || prior=("$STUDY_ROOT/round-$((round - 1))/manifest.jsonl")
  for attempt in $(seq "$MAX_REOPENS"); do
    wait_for_other_feeders
    log "round $round attempt $attempt: submitting"
    "$STUDY_SCRIPTS/submit_round.sh" "$round" "${prior[@]}" || log "round $round: submit stopped early"
    while :; do
      status=$("$PYTHON" -m evaluation.study reopen "$STUDY_ROOT/round-$round/plan.jsonl" \
        --manifest "$STUDY_ROOT/round-$round/manifest.jsonl" \
        --margin-seconds "$USAGE_RESET_MARGIN_SECONDS" --fallback-seconds "$USAGE_FALLBACK_SECONDS")
      state=$("$PYTHON" -c 'import json, sys; print(json.loads(sys.argv[1])["state"])' "$status")
      [ "$state" = pending ] || break
      sleep "$POLL_SECONDS"
    done
    log "round $round: $status"
    if [ "$state" = unsubmitted ]; then sleep "$POLL_SECONDS"; continue; fi
    [ "$state" = limited ] || continue 2
    wait=$("$PYTHON" -c 'import json, sys; print(int(json.loads(sys.argv[1])["retry_in_seconds"]))' "$status")
    log "round $round: usage limit, retrying in $wait s"
    sleep "$wait"
  done
  log "round $round: still limited after $MAX_REOPENS attempts"
  exit 1
done
log "rounds $ROUNDS done"
