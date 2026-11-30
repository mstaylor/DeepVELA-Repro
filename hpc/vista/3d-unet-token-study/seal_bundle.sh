#!/usr/bin/env bash
set -euo pipefail
TASK_ID=${1:?usage: seal_bundle.sh TASK_ID SOURCE_ID}
SOURCE_ID=${2:?usage: seal_bundle.sh TASK_ID SOURCE_ID}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env.sh"
DIR=$EVALUATION_BUNDLE_DIR/$TASK_ID
for name in masked.txt source.tar.gz; do
  [ -f "$DIR/$name" ] || { echo "$DIR/$name is missing: stage the masked source first" >&2; exit 2; }
done
cd "$REPO"
commit=$("$PYTHON" -c 'import sys; from evaluation.task_prompt import load; print(load(sys.argv[1]).repo["commit"])' "$SOURCE_ID")
"$PYTHON" -m evaluation.task_prompt "$SOURCE_ID" --out "$DIR/prompt.md"
printf 'task_id: %s\nsource_id: %s\ncommit: %s\n' "$TASK_ID" "$SOURCE_ID" "$commit" > "$DIR/manifest.yaml"
"$PYTHON" -m evaluation.bundle seal "$TASK_ID"
"$PYTHON" -m evaluation.bundle check "$TASK_ID"
