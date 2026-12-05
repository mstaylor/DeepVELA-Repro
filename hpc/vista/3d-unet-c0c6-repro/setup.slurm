#!/bin/bash
#SBATCH --job-name=c0c6-setup
#SBATCH --partition=gg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --output=jobs/%x-%j.out
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env.sh"
ENV_DIR=$STUDY_ROOT/env
mkdir -p "$AGENT_BIN_DIR" "$ENV_DIR" "$RUNS_ROOT" "$PLANS_ROOT" "$CACHE_ROOT"
[ -f "$EXP_REPO/evaluation/prepare.py" ] || { echo "$EXP_REPO holds no DeepVela-Repro-Experiments copy: run stage.sh first" >&2; exit 2; }
[ -f "$BUNDLE_ROOT/bundle.yaml" ] || { echo "$BUNDLE_ROOT holds no C0-C6 bundle: run stage.sh first" >&2; exit 2; }
[ -x "$STUDY_PYTHON" ] || { echo "$STUDY_PYTHON is missing: run the token study's setup.slurm first" >&2; exit 2; }

if [ ! -x "$AGENT_BIN_DIR/uv" ]; then
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$AGENT_BIN_DIR" UV_NO_MODIFY_PATH=1 sh
fi
"$AGENT_BIN_DIR/uv" --version | tee "$ENV_DIR/uv_version.txt"
[ -x "$HARNESS_PYTHON" ] || "$AGENT_BIN_DIR/uv" venv --python "$VENV_PYTHON" "$HARNESS_VENV"
"$AGENT_BIN_DIR/uv" pip install --python "$HARNESS_PYTHON" -r "$EXP_REPO/requirements.txt"
"$AGENT_BIN_DIR/uv" pip freeze --python "$HARNESS_PYTHON" > "$ENV_DIR/harness_venv_freeze.txt"

if [ -n "$CODEX_VERSION" ]; then
  package=$CODEX_PACKAGE_ROOT/$CODEX_VERSION
  if [ ! -x "$package/bin/codex" ]; then
    url=${CODEX_URL_TEMPLATE//\{version\}/$CODEX_VERSION}
    mkdir -p "$package"
    curl -fL --retry 5 "$url" | tar -xz -C "$package"
    [ -x "$package/bin/codex" ] && [ -x "$package/bin/codex-code-mode-host" ] || { echo "$url is not the full Codex package" >&2; exit 2; }
  fi
  ln -sfn "$package/bin/codex" "$AGENT_BIN_DIR/codex"
fi
"$AGENT_BIN_DIR/codex" --version | tee "$ENV_DIR/codex_version.txt"

preferences=$EXP_REPO/docs/local-preferences.local.md
created=$(cd "$EXP_REPO" && "$HARNESS_PYTHON" -m evaluation.setup --init | head -1)
echo "$created"
if [[ "$created" == created* ]]; then
  answers=(
    --answer "## 1. Bundle root=\`$BUNDLE_ROOT\`"
    --answer "## 2. Runs root=\`$RUNS_ROOT\`"
    --answer "### Where runs execute=$COMPUTE"
    --answer "- GPU model for runs=$GPU_NAME"
    --answer "### Environment strategy=a fresh uv-managed virtual environment per run"
    --answer "- Arms to run=all three"
    --answer "- Agent harness and model=Codex, \`$MODEL\`, reasoning effort \`$EFFORT\`, Codex CLI $CODEX_VERSION"
    --answer "- Help level=autonomous"
    --answer "## 5. Shared cache directory=\`$CACHE_ROOT\`"
  )
  [ -z "$JUDGE" ] || answers+=(--answer "- Judge for claims=$JUDGE")
  (cd "$REPO" && "$STUDY_PYTHON" -m evaluation.campaign preferences --file "$preferences" "${answers[@]}")
fi
cp "$preferences" "$ENV_DIR/local-preferences.local.md"

rm -rf "$INPUT_FROM"
mkdir -p "$INPUT_FROM/data" "$INPUT_FROM/model"
for case_dir in "$KITS_RAW_SOURCE"/case_*; do
  ln -s "$case_dir" "$INPUT_FROM/data/$(basename "$case_dir")"
done
ln -s "$MODEL_SOURCE" "$INPUT_FROM/model/$(basename "$MODEL_SOURCE")"
cd "$EXP_REPO"
"$HARNESS_PYTHON" -m evaluation.warmup "$INPUT_SOURCE_ID" --from "$INPUT_FROM" 2>&1 | tee "$ENV_DIR/warmup.log"
"$HARNESS_PYTHON" -m evaluation.warmup "$INPUT_SOURCE_ID" 2>&1 | tee -a "$ENV_DIR/warmup.log"
"$HARNESS_PYTHON" -m evaluation.setup 2>&1 | tee "$ENV_DIR/setup_report.txt"
echo "setup done"
