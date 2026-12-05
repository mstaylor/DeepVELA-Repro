#!/usr/bin/env bash
set -uo pipefail
source "${SCALING_HERE:?}/env.sh"
export RANK=${SLURM_PROCID:?} RANKS=${SLURM_NTASKS:?}
rank_dir=$EXEC_DIR/plain-rank$RANK
mkdir -p "$rank_dir"
nvidia-smi --query-gpu=timestamp,power.draw,memory.used,utilization.gpu --format=csv,nounits \
    -l "$GPU_SAMPLE_SECONDS" > "$rank_dir/gpu.csv" 2>&1 &
sampler=$!
start=$(date +%s.%N)
bash "$BENCH_RUNNER/run_plain.sh" "$SCALING_HERE/workload.conf"
status=$?
end=$(date +%s.%N)
kill "$sampler" 2>/dev/null
printf '{"rank": %d, "host": "%s", "start": %s, "end": %s, "seconds": %s, "exit_status": %d}\n' \
    "$RANK" "$(hostname)" "$start" "$end" "$(awk -v a="$start" -v b="$end" 'BEGIN { printf "%.3f", b - a }')" \
    "$status" > "$rank_dir/rank_time.json"
exit "$status"
