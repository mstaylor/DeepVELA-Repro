# MLPerf 3D U-Net token study on TACC Vista

This directory runs the agent sessions of the Fig. 4 token study (`docs/vista-3d-unet-token-study-plan.md`) on Vista. Each agent session runs inside its own exclusive `gh` node job, as TACC requires for AI assisted work. The login node only prepares workspaces and calls `sbatch` and `squeue`.

## Files

| File | Runs on | Purpose |
|------|---------|---------|
| `env.sh` | login and compute node | Paths, harness, model, Slurm settings, session cap, study matrix. Every value can be overridden from the environment. |
| `session.slurm` | `gh` | Runs one prepared session in its `ws/` under `timeout`, samples `nvidia-smi`, and writes `session.json` |
| `submit_round.sh` | login node | Plans, prepares and submits one round, keeping at most `MAX_SUBMITTED` jobs queued |
| `run_rounds.sh` | login node | Runs `ROUNDS` in order unattended: submits a round, waits for its sessions, sets aside each one the harness plan's usage limit cut short, waits for the reset time the harness printed, and resubmits, up to `MAX_REOPENS` times per round |
| `setup.slurm` | `gg` | Installs `uv`, the DeepVELA venv and the chosen agent CLI under `$WORK`, and links the cached KiTS19 cases (without `EXCLUDED_CASES`) and model into the repository's `.cache/3d-unet-kits19/` |
| `seal_bundle.sh` | login node | Renders a task's prompt against the Vista repository paths, writes its `manifest.yaml` and seals the bundle, from the staged `masked.txt` and `source.tar.gz` |
| `stage.sh` | local | Copies this repository to `$WORK/DeepVELA-Repro`, and the sealed bundles in `LOCAL_BUNDLE_DIR` to the study's bundle root |
| `fetch_results.sh` | local | Copies the manifests, plans and environment record, and from each run only the files the analysis reads (transcripts, `session.json`, `agent.log`, platform and GPU samples, Slurm log, `ws/report.json`, `ws/SCORE_REPORT.md`), to `results/`. Workspaces, caches and container storage stay on Vista |

The study's results live in `results/`: `sessions.csv` (one row per session), `tables/` (the figure's tables and `accuracy.csv`), `runs/` (the per-session files above), `pilot/`, the sealed bundles (`bundles/` for C0, `bundles-c1-c6/`), and the round manifests and plans, C0 under `round-*/` and C1 to C6 under `c1c6/round-*/`. The figure is in `charts/`.

The Python side is `evaluation/study.py` (plan, prepare, submit), `evaluation/traces.py` (one CSV row per session) and `evaluation/token_figure.py` (the figure and tables).

## Setup

1. `stage.sh` from this machine.
2. On Vista, from `$WORK/DeepVELA-Repro/hpc/vista/3d-unet-token-study`, submit `setup.slurm` to `gg` with `HARNESS`, its version (`CODEX_VERSION` or `CLAUDE_VERSION`) and `UV_VERSION` set.
3. Build each condition's masked source on this machine with `python -m evaluation.mask_source dataset/masks/mlperf-c0-c6/3d-unet-kits19.json cN --clone .cache/sources/inference --out <dir>/3d-unet-kits19-vista-cN`, stage the folders with `LOCAL_BUNDLE_DIR=<dir> stage.sh`, and on the login node run `seal_bundle.sh 3d-unet-kits19-vista-cN SOURCE_ID` for each. C0, C1, C3 and C6 use the source `mlperf-c0-c6/3d-unet-kits19-vista`; C2, C4 and C5 change the prompt and use `mlperf-c0-c6/3d-unet-kits19-vista-cN`. The prompt names the repository's absolute cache paths, so it is rendered on Vista and not on the staging machine.
4. Log the agent CLI in once. Its credentials stay in `$HOME` and each session links to them.

## Running a round

```bash
nohup hpc/vista/3d-unet-token-study/submit_round.sh 1 > round-1.log 2>&1 &
nohup hpc/vista/3d-unet-token-study/submit_round.sh 2 $STUDY_ROOT/round-1/manifest.jsonl > round-2.log 2>&1 &
```

`run_rounds.sh` does both, unattended, and reruns sessions the plan's usage limit cut short:

```bash
nohup hpc/vista/3d-unet-token-study/run_rounds.sh > rounds.log 2>&1 &
```

Round two starts only after every round one session has finished, because each round two workspace is a copy of its round one workspace. `PRIOR_EXCLUDE` lists path or file name patterns left out of that copy.

Every step resumes. A rerun of `submit_round.sh` keeps the existing plan, prepares only cells without a run, and submits only runs missing from the manifest. `session.slurm` refuses a run that already has `session.json`.

## Per run outputs

| Path | Content |
|------|---------|
| `launch.json` | What `evaluation.prepare` set up, including `prior_run` for round two |
| `codex-home/sessions/` or `claude-home/projects/` | The harness transcripts, including subagents |
| `agent.log` | The harness stdout and stderr |
| `session.json` | Job, node, harness, model, wall seconds, exit code, and `timed_out` when the cap ended the session |
| `session-platform.txt`, `gpu.csv` | GPU and harness version, and GPU samples every `GPU_SAMPLE_SECONDS` |
| `slurm-<job>.out` | The Slurm log |
| `ws/report.json` | The session's measured results |

## Extracting the sessions table and drawing the figure

```bash
RESULTS=hpc/vista/3d-unet-token-study/results
python -m evaluation.traces --runs-root $RESULTS/runs --out $RESULTS/sessions.csv \
  $RESULTS/round-1/manifest.jsonl $RESULTS/round-2/manifest.jsonl \
  $RESULTS/c1c6/round-1/manifest.jsonl $RESULTS/c1c6/round-2/manifest.jsonl
python -m evaluation.token_figure $RESULTS/sessions.csv --charts-dir hpc/vista/3d-unet-token-study/charts \
  --tables-dir $RESULTS/tables --dpi 200
```
