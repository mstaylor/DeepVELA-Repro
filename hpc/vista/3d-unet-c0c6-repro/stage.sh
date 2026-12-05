#!/usr/bin/env bash
set -euo pipefail
HOST=${VISTA_HOST:-vista}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STUDY_REPO_LOCAL=$(cd "$HERE/../../.." && pwd)
EXP_REPO_LOCAL=${EXP_REPO_LOCAL:-$HOME/DeepVela-Repro-Experiments}
ssh -O check "$HOST"
remote_work=$(ssh "$HOST" 'echo $WORK')
remote_scratch=$(ssh "$HOST" 'echo $SCRATCH')
REMOTE_REPO=${REPO:-$remote_work/DeepVELA-Repro}
REMOTE_EXP_REPO=${EXP_REPO:-$remote_work/DeepVela-Repro-Experiments}
REMOTE_BUNDLES=${BUNDLE_ROOT:-$remote_scratch/c0c6-repro/bundles}
ssh "$HOST" "mkdir -p '$REMOTE_REPO/hpc/vista/3d-unet-c0c6-repro/jobs' '$REMOTE_EXP_REPO' '$REMOTE_BUNDLES'"
rsync -as --exclude .idea --exclude .cache --exclude __pycache__ --exclude jobs --exclude charts --exclude results \
  "$STUDY_REPO_LOCAL/" "$HOST:$REMOTE_REPO/"
rsync -as --exclude .idea --exclude .venv --exclude .git --exclude __pycache__ --exclude local-preferences.local.md \
  "$EXP_REPO_LOCAL/" "$HOST:$REMOTE_EXP_REPO/"
rsync -as "$EXP_REPO_LOCAL/dataset/mlperf-c0-c6/" "$HOST:$REMOTE_BUNDLES/"
VELA_SCRIPTS_LOCAL=${VELA_SCRIPTS_LOCAL:-$HOME/VelaBench/archive/scripts}
[ ! -d "$VELA_SCRIPTS_LOCAL" ] || rsync -as --exclude __pycache__ "$VELA_SCRIPTS_LOCAL/" "$HOST:$remote_work/velabench-scripts/"
echo "staged $STUDY_REPO_LOCAL to $HOST:$REMOTE_REPO, $EXP_REPO_LOCAL to $HOST:$REMOTE_EXP_REPO and its C0-C6 bundles to $HOST:$REMOTE_BUNDLES"
