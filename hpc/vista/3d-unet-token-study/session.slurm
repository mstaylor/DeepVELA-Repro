#!/bin/bash
#SBATCH --job-name=deepvela-session
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
set -euo pipefail
STUDY_SCRIPTS=${STUDY_SCRIPTS:-${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")}}
source "$STUDY_SCRIPTS/env.sh"
RUN=${RUN:?RUN must name a run directory evaluation.prepare created}
WS=$RUN/ws
export PATH=$AGENT_BIN_DIR:$PATH

launch_field() {
  python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]] or "")' "$RUN/launch.json" "$1"
}

[ -f "$RUN/launch.json" ] && [ -f "$WS/prompt.md" ] || { echo "$RUN is not a prepared run" >&2; exit 2; }
[ "$(launch_field autonomy)" = "True" ] || { echo "$RUN was not prepared with --autonomy" >&2; exit 2; }
[ ! -e "$RUN/session.json" ] || { echo "$RUN already ran" >&2; exit 2; }

case "$HARNESS" in
  codex)
    agent_command=$(launch_field codex_command)
    ;;
  claude)
    mkdir -p "$RUN/claude-home"
    ln -sfn "$CLAUDE_CREDENTIALS" "$RUN/claude-home/.credentials.json"
    export CLAUDE_CONFIG_DIR=$RUN/claude-home
    model_flag=""
    [ -z "$MODEL" ] || model_flag="--model $(printf '%q' "$MODEL")"
    agent_command="claude -p --dangerously-skip-permissions $model_flag --output-format stream-json --verbose < $(printf '%q' "$WS/prompt.md")"
    ;;
  *)
    echo "HARNESS must be codex or claude, not $HARNESS" >&2
    exit 2
    ;;
esac

{
  echo "job_id=${SLURM_JOB_ID:-} host=$(hostname) partition=${SLURM_JOB_PARTITION:-} harness=$HARNESS model=$MODEL"
  nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv
  "$HARNESS" --version
} > "$RUN/session-platform.txt" 2>&1 || true

gpu_sampler=""
if [ "$GPU_SAMPLE_SECONDS" -gt 0 ] && command -v nvidia-smi > /dev/null; then
  nvidia-smi --query-gpu=timestamp,power.draw,memory.used,utilization.gpu --format=csv -l "$GPU_SAMPLE_SECONDS" > "$RUN/gpu.csv" 2>&1 &
  gpu_sampler=$!
fi

start=$(date +%s.%N)
set +e
(cd "$WS" && timeout --signal=TERM --kill-after="$SESSION_KILL_AFTER_SECONDS" "$SESSION_CAP_SECONDS" bash -c "$agent_command") > "$RUN/agent.log" 2>&1
exit_code=$?
set -e
end=$(date +%s.%N)
[ -z "$gpu_sampler" ] || kill "$gpu_sampler" 2> /dev/null || true

python3 - "$RUN/session.json" "$start" "$end" "$exit_code" "$HARNESS" "$MODEL" <<'EOF'
import json, os, socket, sys
path, start, end, code, harness, model = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), *sys.argv[5:7]
json.dump({"job_id": os.environ.get("SLURM_JOB_ID"), "node": socket.gethostname(), "harness": harness,
           "model": model or None, "start": start, "end": end, "wall_seconds": round(end - start, 1),
           "exit_code": code, "timed_out": code in (124, 137)}, open(path, "w"), indent=2)
EOF
echo "session done: exit $exit_code"
