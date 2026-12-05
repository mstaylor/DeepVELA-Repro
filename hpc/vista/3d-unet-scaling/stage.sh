#!/usr/bin/env bash
set -euo pipefail
HOST=${VISTA_HOST:-vista}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ssh -O check "$HOST"
REMOTE_ROOT=${MLPERF_ROOT:-$(ssh "$HOST" 'echo $SCRATCH')/mlperf-3dunet}
ssh "$HOST" "mkdir -p '$REMOTE_ROOT/scaling-scripts/jobs'"
rsync -as --exclude jobs --exclude __pycache__ "$HERE/" "$HOST:$REMOTE_ROOT/scaling-scripts/"
echo "staged to $HOST:$REMOTE_ROOT/scaling-scripts"
