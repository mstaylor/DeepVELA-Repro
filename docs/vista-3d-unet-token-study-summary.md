# Reproducing the DeepVELA 3D U-Net Masking Study with Token Counts on TACC Vista

## Purpose

The DeepVELA paper (Fig. 4) reports a controlled study of agent driven reproduction for MLPerf Inference 3D U-Net. It removes one category of reference information at a time (conditions C0 to C6), runs three agent workflows on each condition, and compares a fresh workspace with a second round that starts from the first round's outputs. The paper reports agent tool calls and implementation contract errors. This work reruns that study end to end on TACC Vista and adds the number of tokens each session consumed, so that agent effort can be reported in tokens beside tool calls.

## What was run

| Item | Setting |
|---|---|
| Platform | TACC Vista, one NVIDIA GH200 node per session (aarch64), Slurm partitions `gh-dev` and `gh` |
| Agent harness and model | Codex 0.151.0-alpha.7.2 with GPT-5.6 Sol (`gpt-5.6-sol`), the pairing the paper identifies in its logs |
| Conditions | C0 full reference, C1 software masked, C2 problem masked, C3 dataset masked, C4 metrics masked, C5 reference solution masked, C6 documentation masked |
| Workflows | Prompt-Only, Skill-guided, Builder + Skill |
| Trials | three per condition and workflow |
| Rounds | round one from a fresh workspace, round two from that trial's round one outputs |
| Sessions | 7 conditions x 3 workflows x 3 trials x 2 rounds = 126, each capped at one hour |
| Measured per session | tool calls, failed calls, tokens (uncached input, cache read, output), wall time, exit status, and the reported mean, kidney and tumor DICE |

All 126 sessions ran to completion. One session (C5, Builder + Skill, round one) reached the one hour cap. No session was interrupted by a usage limit.

## Figure

![Mean tool calls (top) and tokens (bottom) per MLPerf 3D U-Net session on TACC Vista](../hpc/vista/3d-unet-token-study/charts/fig4_tokens_calls.png)

The layout follows the paper's Fig. 4. Each workflow has one bar per condition. The pale bar is the round one (fresh workspace) mean and the solid bar in front of it is the round two (prior artifacts) mean. The filled dot marks the round one mean, the hollow dot marks the round two mean, and the percentage below each bar is the change from round one to round two. The top panel corresponds to the paper's top panel. The bottom panel replaces the paper's implementation contract error panel with tokens per session, because the error counts come from manual adjudication that cannot be recomputed from transcripts. Bars show means only. The spread across trials is in `hpc/vista/3d-unet-token-study/results/tables/cell_spread.csv`.

## Results

### Accuracy

The MLPerf reference for this model is a mean DICE of 0.86170. Our unmasked reproduction gives 0.86168 (kidney 0.9347, tumor 0.7887).

| Condition | Sessions matching our reference value | Other outcomes |
|---|---|---|
| C0 Full reference | 18 of 18 | |
| C1 Software masked | 18 of 18 | |
| C2 Problem masked | 18 of 18 | one reports 0.86167, a rounding difference |
| C3 Dataset masked | 18 of 18 | |
| C4 Metrics masked | 11 of 18 | 7 report kidney 0.9483 and mean 0.8685 with the correct tumor score |
| C5 Reference solution masked | 1 of 18 | 5 more fall within the MLPerf 99% target (0.85998 and 0.85584), 11 are well below it (0.764 to 0.766, and 0.616), 1 timed out |
| C6 Documentation masked | 18 of 18 | |

Three observations follow.

1. Removing software, problem, dataset or documentation information did not prevent an exact reproduction in any session.
2. In C4 the paper reports that every session blocks because no workflow recovers the missing evaluator. In our study no session blocked. The agents wrote their own evaluator and 11 of 18 reproduced the reference exactly. The other 7 computed the kidney score over a different region than the MLPerf evaluator while matching the tumor score, which inflates the mean above the reference. The masked source contains no trace of the evaluator, and no agent cloned the MLPerf repositories, so the agents appear to rely on prior knowledge of the MLPerf and KiTS19 evaluation code. Our C4 task prompt also asks the agent to compute the accuracy, which likely invites reconstruction rather than a block.
3. In C5 the agents had to rebuild the network from the checkpoint weights. Most rebuilt networks load the weights but produce lower DICE, which points to architectural details that the weights alone do not determine. The paper reports seven of nine C5 successes. Our stricter setting (the MLPerf training and inference repositories are forbidden) and our exact match criterion give one of eighteen, or six of eighteen at the MLPerf 99% target.

### Tool calls and the effect of prior artifacts

Starting from round one outputs reduces tool calls in most cells, as in the paper.

| Workflow | Mean change in tool calls, ours | Mean change in tool calls, paper | Mean change in tokens, ours |
|---|---|---|---|
| Prompt-Only | -43% | -37% | -49% |
| Skill-guided | -72% | -43% | -75% |
| Builder + Skill | -30% | -31% | -39% |

The averages are similar for Prompt-Only and Builder + Skill, and our Skill-guided reduction is larger. Cell by cell, our reduction is larger than the paper's in 17 of 21 cells, and the pattern across cells does not track the paper's (correlation of the 21 cell reductions about zero). Two cells move the other way. In C6, Prompt-Only and Builder + Skill use more calls and tokens in round two than in round one (+28% and +81% calls). We have not yet examined these sessions.

### Tokens

1. Sessions are much larger than the paper's 3D U-Net inventory suggests. A round one session used a median of 5.1 million tokens (range 1.3 to 23.4 million), against about 0.6 to 1.2 million per session in the paper's Table XVIII. The difference is consistent across conditions, so it likely reflects the harness, the model or the aarch64 platform rather than the masks. This is why the comparison with the paper rests on relative effects.
2. About 98% of all tokens are cache reads. Output tokens are a small share.
3. Builder + Skill is the most expensive workflow. Over all 126 sessions it used 97% more tokens than Prompt-Only, while Skill-guided used 6% fewer. The paper reports +31% and +15% for the full task MLPerf inventory, a different cohort, so the numbers are indicative only.
4. Masking the metrics (C4) and the reference solution (C5) raises round one effort most for Builder + Skill (15.0 and 12.5 million tokens per session, against 7.2 million in C0).
5. The full study used 547 million tokens and 29 node hours of session time.

## Differences from the paper

1. The paper's masked bundles were not available, so C1 to C6 were rebuilt from the paper's descriptions of each mask (Table V). Each mask is an explicit, recorded edit of the MLPerf source at a pinned commit and rebuilds byte for byte.
2. The C4 prompt asks the agent to compute the accuracy from the LoadGen log. The C5 task supplies the fp32 checkpoint and forbids the public MLPerf training and inference repositories.
3. Sessions ran on GH200 (aarch64) nodes, not on an x86 A100 machine. Agents spend part of their effort on aarch64 environment problems such as PyTorch wheels, which affects absolute counts.
4. The paper does not confirm which harness and model ran its 3D U-Net study. We used the one pairing its logs identify.
5. Implementation contract errors were not adjudicated, so the paper's bottom panel is not reproduced.

## Open questions for the paper's authors

1. Which harness and model ran the 3D U-Net study, and how were tokens counted for Table XVIII?
2. What was the exact round two rule, and what did the C4 and C5 prompts and bundles contain?
3. Would the original bundles be available, so the C4 and C5 differences can be separated from differences in mask construction?

## Where the material is

| Item | Location in DeepVELA-Repro |
|---|---|
| Figure | `hpc/vista/3d-unet-token-study/charts/fig4_tokens_calls.png` |
| One row per session | `hpc/vista/3d-unet-token-study/results/sessions.csv` |
| Accuracy per session | `hpc/vista/3d-unet-token-study/results/tables/accuracy.csv` |
| Cell means and trial spread, token composition, session inventory | `hpc/vista/3d-unet-token-study/results/tables/` |
| Session transcripts, manifests, mask specification and bundles | `hpc/vista/3d-unet-token-study/results/` and `dataset/masks/mlperf-c0-c6/` |
| Study plan and run instructions | `docs/vista-3d-unet-token-study-plan.md` and `hpc/vista/3d-unet-token-study/README.md` |
