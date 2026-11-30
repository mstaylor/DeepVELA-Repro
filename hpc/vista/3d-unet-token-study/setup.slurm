#!/bin/bash
#SBATCH --job-name=deepvela-setup
#SBATCH --partition=gg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:00:00
#SBATCH --output=jobs/%x-%j.out
set -euo pipefail
source "$SLURM_SUBMIT_DIR/env.sh"
ENV_DIR=$STUDY_ROOT/env
mkdir -p "$AGENT_BIN_DIR" "$ENV_DIR" "$STUDY_ROOT/runs" "$STUDY_ROOT/bundles"
[ -f "$REPO/evaluation/prepare.py" ] || { echo "$REPO holds no DeepVELA-Repro copy: run stage.sh first" >&2; exit 2; }

if [ ! -x "$AGENT_BIN_DIR/uv" ]; then
  curl -LsSf "https://astral.sh/uv/${UV_VERSION:?UV_VERSION must be set}/install.sh" \
    | env UV_INSTALL_DIR="$AGENT_BIN_DIR" UV_NO_MODIFY_PATH=1 sh
fi
"$AGENT_BIN_DIR/uv" --version | tee "$ENV_DIR/uv_version.txt"

if [ ! -x "$PYTHON" ]; then
  "$AGENT_BIN_DIR/uv" venv --python "$VENV_PYTHON" "$VENV"
fi
"$AGENT_BIN_DIR/uv" pip install --python "$PYTHON" -r "$REPO/requirements.txt"
"$AGENT_BIN_DIR/uv" pip freeze --python "$PYTHON" > "$ENV_DIR/deepvela_venv_freeze.txt"

case "$HARNESS" in
  codex)
    url=${CODEX_URL_TEMPLATE//\{version\}/${CODEX_VERSION:?CODEX_VERSION must be set}}
    package=$CODEX_PACKAGE_ROOT/$CODEX_VERSION
    rm -rf "$package"
    mkdir -p "$package"
    curl -fL --retry 5 "$url" | tar -xz -C "$package"
    [ -x "$package/bin/codex" ] && [ -x "$package/bin/codex-code-mode-host" ] || { echo "$url is not the full Codex package" >&2; exit 2; }
    rm -f "$AGENT_BIN_DIR/codex"
    ln -s "$package/bin/codex" "$AGENT_BIN_DIR/codex"
    ;;
  claude)
    curl -fsSL "$CLAUDE_INSTALL_URL" | bash -s "${CLAUDE_VERSION:?CLAUDE_VERSION must be set}"
    ln -sfn "$(readlink -f "$HOME/.local/bin/claude")" "$AGENT_BIN_DIR/claude"
    ;;
  *)
    echo "HARNESS must be codex or claude, not $HARNESS" >&2
    exit 2
    ;;
esac
"$AGENT_BIN_DIR/$HARNESS" --version | tee "$ENV_DIR/${HARNESS}_version.txt"

raw=$CACHE_TASK_DIR/kits19_raw_data/kits19/data
mkdir -p "$raw" "$CACHE_TASK_DIR/model" "$CACHE_TASK_DIR/model-checkpoint"
read -r -a excluded <<< "$EXCLUDED_CASES"
for case_dir in "$KITS_RAW_SOURCE"/case_*; do
  name=$(basename "$case_dir")
  [[ " ${excluded[*]} " == *" $name "* ]] && continue
  ln -sfn "$case_dir" "$raw/$name"
done
for name in "${excluded[@]}"; do
  rm -f "$raw/$name"
done
ln -sfn "$MODEL_SOURCE" "$CACHE_TASK_DIR/model/$(basename "$MODEL_SOURCE")"
ln -sfn "$CHECKPOINT_SOURCE" "$CACHE_TASK_DIR/model-checkpoint/$(basename "$CHECKPOINT_SOURCE")"
{
  echo "cases linked: $(find "$raw" -maxdepth 1 -name 'case_*' | wc -l)"
  echo "excluded: $EXCLUDED_CASES"
  md5sum "$MODEL_SOURCE" "$CHECKPOINT_SOURCE"
} | tee "$ENV_DIR/cache_links.txt"
echo "setup done"
