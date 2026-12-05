#!/usr/bin/env bash
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --output=jobs/%x-%j.out
set -euo pipefail
export SCALING_HERE=${SCALING_HERE:?}
source "$SCALING_HERE/env.sh"
export MODE=${MODE:?}
CTR_FLAGS=(--nv)
load_apptainer
nodes=$SLURM_NNODES
config_dir=$SCALING_ROOT/$MODE/N$nodes
mkdir -p "$config_dir"
summary=$SCALING_ROOT/executions.tsv
[ -f "$summary" ] || printf 'mode\tnodes\tjob\texecution\twarmup\twall_s\tranks_s\tmerge_s\tevaluation_s\tmean\tkidney\ttumor\tvalid\n' > "$summary"

for execution in $(seq 1 "$EXECUTIONS"); do
  export EXEC_DIR=$config_dir/job$SLURM_JOB_ID-exec$execution
  mkdir -p "$EXEC_DIR"
  warmup=$(( execution <= WARMUP_EXECUTIONS ? 1 : 0 ))
  t0=$(date +%s.%N)
  srun --ntasks="$nodes" --ntasks-per-node=1 --kill-on-bad-exit=1 bash "$SCALING_HERE/rank.sh"
  t1=$(date +%s.%N)
  if [ "$MODE" = strong ]; then
    log=$EXEC_DIR/mlperf_log_accuracy.json
    ctr "$VENV/bin/python" "$SCALING_HERE/shard.py" merge --source "$PRE" --ranks "$nodes" --run-dir "$EXEC_DIR" \
      --rank-dir 'plain-rank{rank}' --out "$log"
  else
    log=$EXEC_DIR/plain-rank0/mlperf_log_accuracy.json
  fi
  t2=$(date +%s.%N)
  mkdir -p "$EXEC_DIR/postprocessed_data"
  ctr_at "$BENCH" "$VENV/bin/python" -u accuracy_kits.py --preprocessed_data_dir="$PRE" \
    --postprocessed_data_dir="$EXEC_DIR/postprocessed_data" --log_file="$log" > "$EXEC_DIR/accuracy.txt" 2>&1
  t3=$(date +%s.%N)
  read -r mean kidney tumor < <(sed -nE 's/.*mean = ([0-9.]+), kidney = ([0-9.]+), tumor = ([0-9.]+).*/\1 \2 \3/p' \
    "$EXEC_DIR/accuracy.txt") || true
  valid=$([ "${mean:-}" = "$EXPECTED_MEAN" ] && echo 1 || echo 0)
  span() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.3f", b - a }'; }
  printf '%s\t%d\t%s\t%d\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%d\n' "$MODE" "$nodes" "$SLURM_JOB_ID" "$execution" "$warmup" \
    "$(span "$t0" "$t3")" "$(span "$t0" "$t1")" "$(span "$t1" "$t2")" "$(span "$t2" "$t3")" \
    "${mean:-}" "${kidney:-}" "${tumor:-}" "$valid" >> "$summary"
  sha256sum "$log" > "$EXEC_DIR/accuracy_log.sha256"
  if [ "$KEEP_ACCURACY_LOGS" != 1 ]; then
    rm -rf "$EXEC_DIR/postprocessed_data"
    find "$EXEC_DIR" -name mlperf_log_accuracy.json -delete
  fi
  if [ "$valid" != 1 ]; then
    echo "mean Dice ${mean:-none} differs from $EXPECTED_MEAN at N=$nodes $MODE execution $execution, stopping" >&2
    exit 1
  fi
done
echo "$MODE N=$nodes: $EXECUTIONS executions done"
