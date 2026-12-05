#!/usr/bin/env bash
#SBATCH --job-name=c0c6-figure6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=jobs/%x-%j.out
set -euo pipefail
cd "${STUDY_SCRIPTS:?}"
bash figure6_ledger.sh ${VERSIONS_TO_LEDGER:-v1 v2}
