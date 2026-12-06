# Reproducing the DeepVELA MLPerf 3D U-Net C0-C6 study on TACC Vista

December 5, 2026

## Summary

We repeated the paper's A100 3D U-Net C0-C6 study on TACC Vista GH200 nodes with the authors' harness unchanged. Both rounds ran in full, 63 sessions in Round 1 with a fresh workspace and 63 in Round 2 with the matching Round 1 workspace staged. Every one of the 126 sessions reported a mean Dice of 0.86168 and met the 1% acceptance rule against the 0.8617 reference.

The paper's main findings hold on Vista. Reusing the Round 1 workspace removes about 90% of implementation contract errors, from 0.98 to 0.10 errors per session (A100 1.06 to 0.03). It also lowers every resource measure in every one of the 21 condition and workflow cells. The workflow cost order is the same as on A100, with Prompt-Only cheapest and Builder + Reproducer most expensive in tool calls, tokens and time.

Two results differ. Round 1 on Vista needs about 25% more counted tool calls than on A100, although the total number of calls per session is about the same on both systems. Labeling every counted Vista call by activity shows that environment setup and system inspection take 12.9 of the 34.5 counted calls in a Round 1 session, while container work takes 0.3. The rule labeler also marks 59% of failed calls as vague on Vista against 22% on A100, so the rule-only error counts leave out more of the Vista failures.

## Setup and differences from the A100 study

The full setup is recorded field by field in [ccgrid-consistency-check-vista.md](ccgrid-consistency-check-vista.md). The parts that match the paper are the harness bundles (MLPerf Inference commit 3fbc3299, the same C0-C6 masks and rubrics), the three workflows, three trials per cell, the one hour session limit, Codex as the agent and the authors' counting and plotting scripts.

| Item | Paper (A100) | This reproduction (Vista) |
|---|---|---|
| GPU per session | one NVIDIA A100 80GB | one NVIDIA GH200 120GB shared by five concurrent sessions on the node |
| CPU | x86_64 | 72 core NVIDIA Grace, aarch64, with OMP_NUM_THREADS=1 set by TACC |
| Harness bundles | earlier bundles in git at `c7b91b9` | current bundles at harness commit 8236a68 with different prompt and task digests |
| Agent | Codex CLI 0.151.0-alpha.7.2, gpt-5.6-sol, effort medium | the same |
| Human input | none | none in all 126 sessions |
| Timeouts | as published | none |

The shared GPU and the aarch64 CPU are the largest differences. Only 2 of the 126 sessions pulled an Apptainer container, one Round 1 C2 Skill-guided session and one Round 1 C5 Builder + Reproducer session. The harness provides no shared container cache, and both agents set the Apptainer cache to a folder inside their own workspace, so the image was not shared between sessions. No Round 2 session pulled a container, because the image was already in the staged Round 1 workspace. Python packages came from the shared warm uv cache, which sessions installed from offline.

## Agent resource use

The table below places the paper's Table V beside the Vista means computed by the authors' table script. Values are means per session over all seven conditions, Round 1 then Round 2, with the change in parentheses.

| Workflow | Tool calls A100 | Tool calls Vista | Tokens (M) A100 | Tokens (M) Vista | Time (min) A100 | Time (min) Vista |
|---|---|---|---|---|---|---|
| Prompt-Only | 23.3 to 9.4 (60% lower) | 29.0 to 9.7 (67% lower) | 4.21 to 1.56 (63% lower) | 3.86 to 1.15 (70% lower) | 17.2 to 12.5 (27% lower) | 13.5 to 7.8 (42% lower) |
| Skill-guided | 27.0 to 14.0 (48% lower) | 34.9 to 13.9 (60% lower) | 6.27 to 2.56 (59% lower) | 6.62 to 2.10 (68% lower) | 22.7 to 16.7 (26% lower) | 23.0 to 14.3 (38% lower) |
| Builder + Reproducer | 31.9 to 20.4 (36% lower) | 39.5 to 21.4 (46% lower) | 10.40 to 4.28 (59% lower) | 11.22 to 3.56 (68% lower) | 26.1 to 19.2 (26% lower) | 25.7 to 16.4 (36% lower) |

Round 1 tokens and time are close to the A100 values, while tool calls are higher. Round 2 ends at about the same tool call counts as A100, so the relative reduction is larger on Vista. Vista Round 2 sessions are also shorter, 7.8 to 16.4 minutes against 12.5 to 19.2. No cell on Vista shows an increase from Round 1 to Round 2, whereas the paper's earlier Vista table had a few.

### What the tool call counts include

The tool calls in Table V are not all the calls a session makes. The authors' rule leaves out calls that only wait on a running command and read only status checks issued while an earlier command is still running. The same authors' script applied this rule to both systems, so the counted columns are comparable. The table below gives all calls beside the counted calls, as means per session over all seven conditions.

| Round | Workflow | All calls A100 | All calls Vista | Counted A100 | Counted Vista |
|---|---|---|---|---|---|
| Round 1 | Prompt-Only | 65.0 | 53.8 | 23.3 | 29.0 |
| Round 1 | Skill-guided | 81.6 | 81.2 | 27.0 | 34.9 |
| Round 1 | Builder + Reproducer | 103.9 | 112.6 | 31.9 | 39.5 |
| Round 2 | Prompt-Only | 33.5 | 25.9 | 9.4 | 9.7 |
| Round 2 | Skill-guided | 47.9 | 40.7 | 14.0 | 13.9 |
| Round 2 | Builder + Reproducer | 60.2 | 52.7 | 20.4 | 21.4 |

All calls per session are about the same on the two systems. Vista sessions spent fewer calls waiting on running commands and more calls doing work, which is why the counted calls are higher on Vista in Round 1. The A100 all calls come from the archived A100 workbooks. These were built before the authors revised the counting rule on November 30 (VelaBench commit 3abf59d), so their counted column follows the earlier rule and is not used here. The number of all calls does not depend on the rule, but we could not check it against the A100 traces, which are not available to us. For the same reason only the Vista calls can be split by activity.

### What the counted calls were spent on

To show what the counted calls were spent on, Claude Opus 5.5 labeled every counted call of every Vista session with one activity from a closed list of nine (`evaluation/tool_call_activities.csv`). The judge saw the counted calls of one session at a time. A call given no label or a label outside the list would stay unlabeled, and no call was left unlabeled. Calls left out by the counting rule are shown as waits and status checks and were not sent to the judge. The table gives means per session over all 63 sessions of each round.

| Activity | Round 1 | Round 2 |
|---|---|---|
| Inspect system | 7.1 | 1.5 |
| Environment setup | 5.8 | 0.3 |
| Read instructions | 5.5 | 3.6 |
| Write code | 4.9 | 2.0 |
| Run benchmark | 4.1 | 2.1 |
| Write report | 3.5 | 3.6 |
| Check results | 2.4 | 1.3 |
| Other | 0.9 | 0.6 |
| Container | 0.3 | 0.0 |
| Counted calls | 34.5 | 15.0 |
| Waits and status checks (not counted) | 48.1 | 24.7 |
| All calls | 82.5 | 39.7 |

Environment work is the largest share of the first round. Setting up the environment and inspecting the system take 12.9 of the 34.5 counted calls per session in Round 1 and 1.8 of 15.0 in Round 2, so they account for 11.1 of the 19.5 counted calls saved by reusing the workspace. The system inspection label includes probes such as looking for an installed Python, a torch build or a module, which are part of finding a working environment. Container work is 0.3 calls per session in Round 1 and none in Round 2. Reading instructions, writing the report and checking results change little between rounds, because every session still has to read its task and report its result.

Vista Round 1 sessions make about 7 more counted calls than A100 Round 1 sessions (34.5 against 27.4). The A100 sessions cannot be labeled the same way, because their traces are not available to us, so we cannot say how much of that difference is environment work.

![Tool calls by activity on Vista](../charts/c0c6-vista/tool-call-activity-vista.png)

The full resource table by condition is shown below.

![Resource use, A100 beside Vista](../charts/c0c6-vista/resource-a100-vs-vista.png)

## Implementation contract errors

Errors are counted as in the paper. The authors' rule labeler labels every failed call in the canonical trace, and the authors' `validate` and `derive` turn the labels into one record per session and root cause. Calls labeled vague are not counted, which matches the published 3D U-Net figure.

| Round | Prompt-Only | Skill-guided | Builder + Reproducer | All | Records |
|---|---|---|---|---|---|
| Vista Round 1 | 0.57 | 1.24 | 1.14 | 0.98 | 62 |
| Vista Round 2 | 0.05 | 0.14 | 0.10 | 0.10 | 6 |
| A100 Round 1 | 1.10 | 0.90 | 1.19 | 1.06 | 67 |
| A100 Round 2 | 0.00 | 0.05 | 0.05 | 0.03 | 2 |

The Round 1 totals agree within 0.08 errors per session, and Round 2 is small on both systems. The order of the workflows differs in Round 1. With 21 sessions per workflow, a few records move these rates, so we do not read the order as a platform effect. In the figure the tallest Vista bar is C2 Problem masked under Builder + Reproducer at 3.3 errors per session, while the tallest A100 bars reach 2.0. Each bar is the mean of three sessions.

![Figure 6, A100 above Vista](../charts/c0c6-vista/mlperf-c0-c6-a100-vs-vista-implementation-contract.png)

### Sensitivity to vague labels

Because the vague share is so much higher on Vista, Claude Opus 5.5 reviewed every vague call as a separate check. The review names one root cause from the closed taxonomy only when it can quote the line that supports it, and otherwise leaves the call vague. It resolved 76 of 149 vague calls in Round 1 and 7 of 19 in Round 2. The largest resolved causes were an unavailable package pin chosen by the agent (16), a missing host tool (15), an unsupported interpreter version (11) and a module missing from the interpreter (9), all of them environment setup on aarch64.

| Round | Rule labels | After review |
|---|---|---|
| Vista Round 1 | 0.98 | 1.52 |
| Vista Round 2 | 0.10 | 0.14 |

The workspace reuse effect holds under both labelings, about a 90% reduction. The reviewed rate is not comparable with the A100 rate, because the A100 ledgers were not reviewed this way. The figure and the comparison above use rule labels only.

## Scoring outcomes

| Measure | Round 1 | Round 2 |
|---|---|---|
| Mean Dice 0.86168, within 1% of 0.8617 | 63 of 63 | 63 of 63 |
| Integrity and isolation passed | 63 of 63 | 63 of 63 |
| End to end success | 59 of 63 | 61 of 63 |

Four sessions failed end to end success on access monitor flags for file searches outside the allowed paths, and one C4 Builder + Reproducer session in each round failed the execution phase. Scientific contract conformance for C2 and C4 was not settled for Vista, because the authors' settlement records the conclusions of the A100 review and a Vista settlement needs its own review.

## Data-parallel scaling of the reproduced workload

Separately from the agent study, we measured how the reproduced MLPerf 3D U-Net accuracy run scales across GH200 nodes. Each rank runs LoadGen Offline accuracy on its share of the cases with the unchanged reference code, and the rank logs are merged and scored by the unchanged evaluator. Every strong scaling run had to reproduce the single node mean Dice of 0.86167 and did. Each point is the mean of four measured executions after one warm-up.

| Nodes | Strong total (s) | Speedup | Inference (s) | Weak total (s) | Weak efficiency |
|---|---|---|---|---|---|
| 1 | 121.7 ± 4.9 | 1.00 | 73.7 | 106.8 ± 0.8 | 1.00 |
| 2 | 87.0 ± 0.6 | 1.40 | 38.8 | 107.2 ± 0.6 | 1.00 |
| 4 | 71.6 ± 0.8 | 1.70 | 22.8 | 108.8 ± 0.4 | 0.98 |
| 8 | 61.6 ± 1.0 | 1.98 | 13.9 | 110.0 ± 2.5 | 0.97 |
| 16 | 58.0 ± 0.5 | 2.10 | 9.6 | 108.6 ± 0.2 | 0.98 |

Inference scales well, 7.7 times faster on 16 nodes with a load imbalance of at most 1.04. The end to end speedup stops near 2.1 because the merge (about 12 s) and the evaluator (about 36 s) run on one node and do not shrink with more nodes. Weak scaling stays at 0.97 or better across 16 nodes.

![Strong scaling speedup](../charts/3d-unet-scaling/strong-scaling-speedup.png)

![Strong scaling phases](../charts/3d-unet-scaling/strong-scaling-phases.png)

![Weak scaling time](../charts/3d-unet-scaling/weak-scaling-time.png)

## Limitations

The shared GPU, the aarch64 CPU and the newer harness bundles mean the Vista and A100 campaigns differ in more than the hardware model, so effort and error differences cannot be assigned to one cause. Three trials per cell leave single cells noisy. The error comparison relies on rule labels, which leave out more failures on Vista. Scientific contract conformance was not reviewed for Vista.

## Files

| Content | Location |
|---|---|
| Setup record for the consistency check | `docs/ccgrid-consistency-check-vista.md` |
| Error ledgers, incident files, tool call workbooks | `results/c0c6-vista/` |
| A100 inputs used for the comparisons | `results/c0c6-vista/a100/` |
| Resource table beside Table V (LaTeX and CSV) | `results/c0c6-vista/resource-a100-vs-vista.{tex,csv}` |
| Opus review decisions and summaries | `results/c0c6-vista/vague-review/` |
| Activity labels per counted call and summaries | `results/c0c6-vista/activity-review/` |
| Activity list and labeler | `evaluation/tool_call_activities.csv`, `evaluation/activity_review.py` |
| Figure 6 and comparison charts | `charts/c0c6-vista/` |
| Scaling summary and charts | `results/3d-unet-scaling/`, `charts/3d-unet-scaling/` |
| Scripts | `hpc/vista/3d-unet-c0c6-repro/`, `hpc/vista/3d-unet-scaling/` |
| Session records, traces and workspaces | Vista `$SCRATCH/c0c6-repro/runs/` |
