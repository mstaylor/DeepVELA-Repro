#!/usr/bin/env bash
set -euo pipefail
export SCALING_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SCALING_HERE/env.sh"
read -r -a counts <<< "$NODE_COUNTS"
[[ " ${counts[*]} " == *" 1 "* && " ${counts[*]} " == *" 2 "* ]] || { echo "NODE_COUNTS must include 1 and 2" >&2; exit 2; }
mkdir -p "$SCALING_HERE/jobs" "$SCALING_ROOT"
cd "$SCALING_HERE"
for mode in $MODES; do
  for nodes in "${counts[@]}"; do
    sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --time="$SCALING_TIME" --nodes="$nodes" \
      --job-name="unet-scale-$mode-N$nodes" --export=ALL,SCALING_HERE="$SCALING_HERE",MODE="$mode" scaling.slurm \
      | sed "s/^/$mode N=$nodes job /"
  done
done
