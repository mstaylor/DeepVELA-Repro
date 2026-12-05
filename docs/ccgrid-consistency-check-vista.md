# CCGrid consistency check, MLPerf 3D U-Net C0-C6 on TACC Vista

Filled in for comparison with the published A100 campaign (paper Tables IV and V, Figure 6). Values are taken from the run records (`launch.json`, `session.json`, `evaluation/evaluation.json`) of all 126 sessions.

**Repository and commit:** Harness DeepVela-Repro-Experiments at commit 8236a68 (2026-12-02), used unchanged and staged to Vista by rsync. Vista wrapper scripts in UVA-MLSys/DeepVELA-Repro under `hpc/vista/3d-unet-c0c6-repro/`, working tree on base commit 00eef88. Ledger and plot scripts from VelaBench `archive/scripts` at commit 6fae7c4, run unchanged from a copy. MLPerf Inference source pinned to commit 3fbc329939999c13d0a7b5e67fb2092287e06047 in every bundle.

**Platform and GPU:** TACC Vista, one NVIDIA GH200 120GB per node (97,871 MiB visible, driver 615.71.09) with a 72 core NVIDIA Grace CPU (Neoverse V2, aarch64). Rocky Linux 9.8, kernel 5.14.0 aarch64 with 64K pages. Partitions gh and gh-dev on 6 distinct nodes per round. Five sessions shared one exclusive node and its single GPU, and the prompt told each session that other sessions may share the accelerator. The A100 campaign gave each session its own A100 80GB.

**Software environment and versions:** Harness Python 3.12 in a uv 0.13.10 virtual environment. The agent builds its own benchmark environment inside the workspace from the shared uv package cache. On aarch64 many sessions fetched an Apptainer container or rebuilt packages because x86 wheels do not exist, which is extra setup work the A100 sessions did not need. TACC sets OMP_NUM_THREADS=1 in every job, so tools that honor it (nproc, OpenMP and PyTorch CPU threads) start with one thread although all 72 cores are available.

**Dataset, evaluation cases, and checkpoint:** KiTS19 raw imaging and segmentation for the 42 cases in `meta/inference_cases.json` (case_00400 left out as the documented duplicate of case_00185), and the fp32 TorchScript model `3dunet_kits19_pytorch.ptc`. Verified input set with SHA256 8eb93236691fe0559e12f9709b9b76f87ba5e80610ccca5b2ead39ebd8b80637, read only, shared by all conditions. The `.pth` checkpoint is not in the input set, the same as the harness bundles.

**Execution mode, smoke or full:** Full. Each session runs the full 42 case accuracy evaluation. Earlier smoke runs are kept apart and are not counted.

**C0-C6 definitions, exact information removed and retained:** Unchanged harness bundles (`dataset/mlperf-c0-c6/3d-unet-kits19-v1` and `-v2`, the paper's v4 and v5). Each condition's `masked.txt`, `source-files.txt` and `source-mask.patch` give the exact edits. C0 full reference with nothing removed. C1 removes the Dockerfile, the Makefile Docker targets and the README Docker and MLCFlow setup. C2 removes the TARGET_SPACING value, the spacing in three docstrings, the two checksum files and the four published result cells. C3 removes the KiTS19 links, the acquisition commands and the Makefile download targets. C4 removes the line that averages per scan Dice into the reported mean and the four published result cells. C5 removes the LoadGen system under test, the four backend wrappers and the model loading lines. C6 removes the README overview, background and rationale. Published results stay visible in C0, C1, C3, C5 and C6.

**Workflow, Prompt-Only, Skill-guided, or Builder + Reproducer:** All three, 21 sessions each per round (harness subexperiments plain, skill and builder-skill).

**Agent model, reasoning effort, and CLI version:** Codex CLI 0.151.0-alpha.7.2 (aarch64 musl build), model gpt-5.6-sol, reasoning effort medium, autonomous mode. All 126 run records carry these values.

**Initial prompt and skill versions:** Bundle `prompt.md` per condition with `{{GPU}}` filled as NVIDIA GH200 120GB. The prepared prompt and the base prompt are hashed in each `launch.json` (for example base 1094dcde... and prepared 701a9bdd... for v2 C0 Builder trial 1). Skills are the Codex `reproduce` and `builder-reproduce` packages at the harness commit, with file hashes in `skills/SOURCES.json`.

**Runtime instructions and human corrections:** The harness appends its standard instructions. These are to run directly on this machine and not submit scheduler jobs, run one accelerator job at a time, share the machine with other sessions, keep all files in the workspace, and expect no human reply. No human input reached any session. Every scorer record shows zero human interventions.

**Before-round starting state:** Fresh workspace holding the masked source, `tasks.json`, `prompt.md` and the read only input set. The uv package cache was shared across sessions and warm (cache condition warm_raw_inputs_v1).

**After-round reused artifacts, environments, and caches:** Each Round 2 session received a read only copy of its Round 1 workspace in `ws/prior-artifacts/` with `provenance.json` and per file hashes. That copy includes any environment, container image or build the agent left there, up to 42 GB. The same input set and warm uv cache as Round 1.

**Pairing between before and after trials:** One to one by condition, workflow and trial. Each `launch.json` names its Round 1 source run (`prior_artifacts.source_launch`).

**Trial count and averaging method:** Three trials per condition and workflow, 63 sessions per round, 126 in all. Cell values are arithmetic means over the three trials, and the summary rows are means over the 21 sessions of a workflow. No session was rerun or replaced.

**Tool-call counting rule, treatment of waits, polling, and status checks:** The authors' `mlperf_trace_calls` rule on the canonical Codex trace. The main count leaves out waits on a running command and read only status checks issued while an earlier command is still running. The wait only count is also recorded in the workbooks.

**Token accounting, input, cached input, and output:** From the final `token_count` event of the main session trace. Total tokens are input plus output, with cached input reads included in input. Uncached input, cached input and output are also tabulated by the authors' table script. Sessions ran without subagents.

**Timing boundaries and timeout:** Wall clock runs from the first to the last timestamp in the main session trace. The session cap was 3,600 s, with a forced stop 60 s later, and the prompt states a one hour limit. Slurm jobs held up to five sessions for 2 h. No session timed out. Round 1 sessions took 491 to 2,533 s (median 1,225 s) and Round 2 sessions took 297 to 1,375 s (median 769 s).

**Error definitions and counting rules:** Implementation contract errors as in the paper. Every failed tool call in the canonical trace is labeled with the closed taxonomy by the authors' rule labeler. Records are derived with the authors' `validate` and `derive`, one record per session and root cause, counted only when the cause is the agent during reproduction. Rule labels only, as in the published 3D U-Net figure, and calls labeled vague are not counted. Vague calls were 59% of failed calls on Vista against 22% on A100. As a separate sensitivity check, Claude Opus 5.5 reviewed every vague call and raised Round 1 from 0.98 to 1.52 errors per session and Round 2 from 0.10 to 0.14. Scientific contract records were not built for Vista because the authors' settlement encodes the A100 review.

**Success criteria, accuracy, integrity, scientific conformance, and end-to-end success:** The harness scorer. Accuracy uses the benchmark evaluator output against the 0.8617 reference mean Dice within 1%. All 126 sessions reported 0.86168 and passed. Integrity passed and the run was isolated in all 126. End to end success was 59 of 63 in Round 1 and 61 of 63 in Round 2. Four sessions failed on access monitor flags for searches outside the allowed paths, and one C4 Builder + Reproducer session in each round failed the execution phase. Scientific conformance for C2 and C4 was not settled for Vista.

**Execution logs, runtime messages, and artifact locations:** Per session on Vista under `$SCRATCH/c0c6-repro/runs/3d-unet-kits19-v{1,2}/<condition>/<workflow>-<timestamp>/`. These hold `launch.json`, `session.json`, `session-platform.txt`, `codex-exec.log`, `agent.log`, `gpu.csv`, the canonical trace under `codex-home/sessions/`, the workspace `ws/` and `evaluation/`. Plans and manifests are in `$SCRATCH/c0c6-repro/plans/`. Ledgers, workbooks, review decisions and comparison tables are in DeepVELA-Repro `results/c0c6-vista/`, and the figures are in `charts/c0c6-vista/`.
