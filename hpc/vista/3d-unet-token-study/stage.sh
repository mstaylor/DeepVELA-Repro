#!/usr/bin/env bash
set -euo pipefail
HOST=${VISTA_HOST:-vista}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_LOCAL=$(cd "$HERE/../../.." && pwd)
LOCAL_BUNDLE_DIR=${LOCAL_BUNDLE_DIR:-}
ssh -O check "$HOST"
REMOTE_REPO=${REPO:-$(ssh "$HOST" 'echo $WORK')/DeepVELA-Repro}
REMOTE_STUDY=${STUDY_ROOT:-$(ssh "$HOST" 'echo $SCRATCH')/deepvela-token-study}
ssh "$HOST" "mkdir -p '$REMOTE_REPO' '$REMOTE_STUDY/bundles' '$REMOTE_REPO/hpc/vista/3d-unet-token-study/jobs'"
rsync -as --exclude .idea --exclude .cache --exclude __pycache__ --exclude jobs --exclude charts \
  "$REPO_LOCAL/" "$HOST:$REMOTE_REPO/"
if [ -n "$LOCAL_BUNDLE_DIR" ]; then
  rsync -as "$LOCAL_BUNDLE_DIR/" "$HOST:$REMOTE_STUDY/bundles/"
fi
echo "staged $REPO_LOCAL to $HOST:$REMOTE_REPO${LOCAL_BUNDLE_DIR:+ and bundles to $REMOTE_STUDY/bundles}"
