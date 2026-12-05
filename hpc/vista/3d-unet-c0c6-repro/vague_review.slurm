#!/usr/bin/env bash
#SBATCH --job-name=c0c6-vague-review
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=jobs/%x-%j.out
set -euo pipefail
cd "${STUDY_SCRIPTS:?}"
source env.sh
export PATH=$CLAUDE_BIN_DIR:$PATH
cd "$REPO"
"$STUDY_PYTHON" -m evaluation.vague_review --errors "${ERRORS:?}" --taxonomy "$EXP_REPO/dataset/failure_taxonomy" \
  --vela-scripts "$VELA_SCRIPTS_SOURCE" --model "${JUDGE#claude:}" --sessions "${SESSIONS:?}" \
  --out "${REVIEW_OUT:?}" --summary "${REVIEW_SUMMARY:?}"
