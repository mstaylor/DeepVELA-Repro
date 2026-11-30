#!/usr/bin/env bash
set -euo pipefail
HOST=${VISTA_HOST:-vista}
RESULTS_DIR=${RESULTS_DIR:-$(cd "$(dirname "$0")" && pwd)/results}
ssh -O check "$HOST"
REMOTE_SCRATCH=$(ssh "$HOST" 'echo $SCRATCH')
REMOTE_STUDY=${STUDY_ROOT:-$REMOTE_SCRATCH/deepvela-token-study}
REMOTE_RUNS=${REPRODUCTION_RUNS_DIR:-$REMOTE_SCRATCH/deepvela-token-study/runs}
MANIFEST_DEST=${MANIFEST_DEST:-$RESULTS_DIR}
mkdir -p "$RESULTS_DIR/runs" "$MANIFEST_DEST"
rsync -as --prune-empty-dirs \
  --include '/*/' --include '/*/*/' \
  --include '/*/*/ws/' --include '/*/*/codex-home/' --include '/*/*/claude-home/' \
  --include '/*/*/codex-home/sessions/***' --include '/*/*/claude-home/projects/***' \
  --include '/*/*/session.json' --include '/*/*/agent.log' --include '/*/*/session-platform.txt' \
  --include '/*/*/gpu.csv' --include '/*/*/slurm-*.out' \
  --include '/*/*/ws/report.json' --include '/*/*/ws/SCORE_REPORT.md' \
  --exclude '*' \
  "$HOST:$REMOTE_RUNS/" "$RESULTS_DIR/runs/"
if ssh "$HOST" test -d "$REMOTE_STUDY/env"; then
  rsync -as --exclude '.venv*/' --exclude 'venv*/' --exclude 'site-packages/' "$HOST:$REMOTE_STUDY/env" "$RESULTS_DIR/"
fi
rsync -as --include 'round-*/' --include '*.jsonl' --include '*.jsonl.*' --include 'rounds.log' --exclude '*' \
  "$HOST:$REMOTE_STUDY/" "$MANIFEST_DEST/"
echo "fetched runs to $RESULTS_DIR/runs and manifests to $MANIFEST_DEST"