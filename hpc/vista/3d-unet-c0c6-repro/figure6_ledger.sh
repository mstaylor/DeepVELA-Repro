#!/usr/bin/env bash
set -euo pipefail
export STUDY_SCRIPTS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$STUDY_SCRIPTS/env.sh"
VELA_SCRIPTS_SOURCE=${VELA_SCRIPTS_SOURCE:-$WORK/velabench-scripts}
VELA_ROOT=${VELA_ROOT:-$STUDY_ROOT/velabench}
EXPECTED=${EXPECTED:-63}
versions=("$@")
[ ${#versions[@]} -gt 0 ] || versions=(v1 v2)
scripts=$VELA_ROOT/docs/MLSys/archive/scripts
data=$VELA_ROOT/docs/MLSys/archive/data

mkdir -p "$scripts" "$data" "$VELA_ROOT/docs/reports" "$VELA_ROOT/dataset" "$VELA_ROOT/runs"
rsync -a --delete --exclude __pycache__ "$VELA_SCRIPTS_SOURCE/" "$scripts/"
rsync -a --delete "$EXP_REPO/dataset/failure_taxonomy/" "$VELA_ROOT/dataset/failure_taxonomy/"
sed -i "s#^RUNS_ROOT = Path(.*)#RUNS_ROOT = Path(\"$VELA_ROOT/runs\")#" "$scripts/mlperf_c0_c6_ledger.py"
"$STUDY_PYTHON" - "$scripts/build_mlperf_c0_c6_errors.py" <<'EOF'
import sys
from pathlib import Path
path = Path(sys.argv[1])
text = path.read_text()
old_v2 = '        "v2": "MLPerf 3D U-Net reference masking v2, C0-C6, three trials per workflow (63 sessions)",\n'
new = ('        "v1": "MLPerf 3D U-Net reference masking on Vista GH200 with fresh masked bundles, C0-C6, three trials per workflow (63 sessions)",\n'
       '        "v2": "MLPerf 3D U-Net reference masking on Vista GH200 with same-arm, same-trial v1 prior artifacts, C0-C6, three trials per workflow (63 sessions)",\n')
if old_v2 in text:
    path.write_text(text.replace(old_v2, new, 1))
EOF

export EVALUATION_JUDGE=$JUDGE PATH=$CLAUDE_BIN_DIR:$PATH
cd "$EXP_REPO"
for version in "${versions[@]}"; do
  manifests=("$PLANS_ROOT/3d-unet-kits19-$version"/trials-*/manifest.jsonl)
  scored=0
  unscored=0
  for run in $("$STUDY_PYTHON" -c 'import json, sys; [print(json.loads(l)["run"]) for p in sys.argv[1:] for l in open(p)]' "${manifests[@]}"); do
    root=$RUNS_ROOT/$run
    if [ -f "$root/session.json" ] && [ ! -f "$root/evaluation/evaluation.json" ]; then
      if "$HARNESS_PYTHON" -m evaluation.scorer "$root/launch.json" --write > "$root/scorer.log" 2>&1; then
        scored=$((scored + 1))
      else
        unscored=$((unscored + 1))
        echo "not scored: $run (see $root/scorer.log)"
      fi
    fi
  done
  echo "$version: scored $scored runs, $unscored failed"
  (cd "$REPO" && "$STUDY_PYTHON" -m evaluation.vela_campaign $(printf -- '--manifest %s ' "${manifests[@]}") \
    --runs-root "$RUNS_ROOT" --expected "$EXPECTED" --out "$VELA_ROOT/runs/3d-unet-kits19-$version/campaign.json")
  (cd "$scripts" && "$STUDY_PYTHON" - "$version" <<'EOF'
import json, sys
from pathlib import Path
import mlperf_c0_c6_ledger as ledger
version = sys.argv[1]
errors = ledger.observed_errors(version)
ledger.artifact_path("3d-unet-kits19", version, "error").write_text(json.dumps({
    "version": version, "source": "Rule-labeled from scorer executions and canonical traces (Vista).",
    "errors": errors}, indent=2) + "\n")
scientific = ledger.artifact_path("3d-unet-kits19", version, "scientific")
if not scientific.exists():
    scientific.write_text(json.dumps({"requirements": []}, indent=2) + "\n")
vague = sum(e["root_cause"] in {"vague", "opaque-command-failure"} for e in errors)
print(f"{version}: {len(errors)} failed executions labeled, {vague} vague")
EOF
  )
  if [ "$EXPECTED" -eq 63 ]; then
    "$STUDY_PYTHON" "$STUDY_SCRIPTS/implementation_ledger.py" --vela-scripts "$scripts" --version "$version"
  fi
done
ls -la "$data"
