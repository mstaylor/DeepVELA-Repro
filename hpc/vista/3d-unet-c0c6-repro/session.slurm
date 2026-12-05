#!/bin/bash
#SBATCH --job-name=c0c6-session
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
set -euo pipefail
STUDY_SCRIPTS=${STUDY_SCRIPTS:-${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")}}
source "$STUDY_SCRIPTS/env.sh"
RUN=${RUN:?RUN must name a run directory evaluation.prepare created}
export PATH=$AGENT_BIN_DIR:$PATH
[ -f "$RUN/launch.json" ] && [ -f "$RUN/ws/prompt.md" ] || { echo "$RUN is not a prepared run" >&2; exit 2; }
[ ! -e "$RUN/session.json" ] || { echo "$RUN already ran" >&2; exit 2; }

{
  echo "job_id=${SLURM_JOB_ID:-} host=$(hostname) partition=${SLURM_JOB_PARTITION:-} model=$MODEL effort=$EFFORT"
  nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv
  codex --version
  echo "nproc: $(nproc)"
} > "$RUN/session-platform.txt" 2>&1 || true

gpu_sampler=""
if [ "$GPU_SAMPLE_SECONDS" -gt 0 ] && command -v nvidia-smi > /dev/null; then
  nvidia-smi --query-gpu=timestamp,power.draw,memory.used,utilization.gpu --format=csv -l "$GPU_SAMPLE_SECONDS" > "$RUN/gpu.csv" 2>&1 &
  gpu_sampler=$!
fi

cd "$EXP_REPO"
start=$(date +%s.%N)
set +e
timeout --signal=TERM --kill-after="$SESSION_KILL_AFTER_SECONDS" "$SESSION_CAP_SECONDS" \
  "$HARNESS_PYTHON" -m evaluation.launch "$RUN/launch.json" > "$RUN/agent.log" 2>&1
exit_code=$?
set -e
end=$(date +%s.%N)
[ -z "$gpu_sampler" ] || kill "$gpu_sampler" 2> /dev/null || true
if [ "$exit_code" -eq 124 ] || [ "$exit_code" -eq 137 ]; then
  "$HARNESS_PYTHON" -m evaluation.launch "$RUN/launch.json" --freeze-only >> "$RUN/agent.log" 2>&1 || true
fi

python3 - "$RUN/session.json" "$start" "$end" "$exit_code" "$MODEL" "$EFFORT" <<'EOF'
import json, os, socket, sys
path, start, end, code, model, effort = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), *sys.argv[5:7]
json.dump({"job_id": os.environ.get("SLURM_JOB_ID"), "node": socket.gethostname(), "harness": "codex",
           "model": model or None, "effort": effort or None, "start": start, "end": end,
           "wall_seconds": round(end - start, 1), "exit_code": code, "timed_out": code in (124, 137)},
          open(path, "w"), indent=2)
EOF
echo "session done: exit $exit_code"
