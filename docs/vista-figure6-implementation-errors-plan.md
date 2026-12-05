# Figure 6 on Vista: implementation contract errors before and after prior artifacts

Goal: the paper's Figure 6 (mean agent-induced implementation contract errors per 3D U-Net session, Round 1 fresh
workspace against Round 2 staged Round 1 workspace, by C0–C6 condition and workflow) drawn the same way from the Vista
v1/v2 campaign, beside the A100 original.

Status: done (2026-12-05). Results and discussion are in [vista-c0c6-reproduction-report.md](vista-c0c6-reproduction-report.md).

## What the figure is

| Element | Encoding |
|---|---|
| x groups | C0 Full reference, C1 Software masked, C2 Problem masked, C3 Dataset masked, C4 Metrics masked, C5 Reference solution masked, C6 Documentation masked |
| bars per group | Prompt-Only (solid), Skill-guided (solid), Builder + Reproducer (hatched) |
| color | one hue per condition |
| dark segment | Round 2 errors per session |
| full bar (dark plus light) | Round 1 errors per session |
| y | errors per session = counted records / 3 trials, axis top 4% above the tallest bar (2.0 on A100, 3.3 on Vista) |

## Counting rule (dataset/failure_taxonomy, experiments repository)

One count per distinct (session, root cause) pair, only when cause is Agent, activity is Reproduction and the root
cause has `counted` = yes. Labels come from the closed lists in `causes.csv`, `activities.csv`,
`contract_categories.csv` and `root_causes.csv`, applied in the README's order. Scientific contract requirements
(C2 spacing, C4 aggregation) are separate records and are not in this figure.

The published 3D U-Net figure uses rule labels only. Calls the rule labeler marks vague are not counted, and the
authors did not review them for 3D U-Net (reviewed labels exist only for BERT). The Vista figure follows the same rule.

## Check against the A100 data first

`docs/reports/mlperf-c0-c6-error-incidents-v4.xlsx` and `-v5.xlsx` (Incidents sheet, rows with no Requirement)
reproduce Table IV and Figure 6 except one cell: the workbook has 3 C0 Prompt-Only records (V4-01..03), the paper 2.

| Round 1 PO/SG/BR | C0 | C1 | C2 | C3 | C4 | C5 | C6 |
|---|---|---|---|---|---|---|---|
| workbook | 3/0/2 | 3/1/6 | 5/6/5 | 4/3/3 | 3/4/1 | 1/4/6 | 5/1/2 |
| paper | 2/0/2 | 3/1/6 | 5/6/5 | 4/3/3 | 3/4/1 | 1/4/6 | 5/1/2 |

Round 2: C1 SG 1 and C1 BR 1, all other cells 0.

The authors' plot script run on the archived A100 ledgers (`archive/data/mlperf-reference-error-incidents-v4.json`
and `-v5.json`) reproduces the published figure, so the figure is drawn from the ledgers and not the workbooks.

## Authors' pipeline (`~/VelaBench/archive/scripts`)

| Script | Role | Use on Vista |
|---|---|---|
| `plot_mlperf_c0_c6_before_after_artifacts.py` | Figure 6 itself: palette, hatching, Calibri, 7.0 x 2.2 in, dark = after, light = before minus after | run unchanged |
| `build_mlperf_c0_c6_errors.py` | builds the incident ledger JSON and workbook for one study version | not used, its `settle_scientific` step encodes the A100 review and fails on Vista runs |
| `mlperf_c0_c6_ledger.py` | reads `campaign.json` and canonical traces, labels each failed call (`_label_execution`), validates, derives records | used through its functions, with `RUNS_ROOT` pointed at the Vista copy |
| `failure_taxonomy.py` | loads the closed labels | used unchanged |
| `build_mlperf_c0_c6_agent_table.py` | Table V resource means | run unchanged for the resource comparison |

The plot counts ledger `cases` whose category is in `implementation_categories`, per (variant, method, trial).

## What was done

1. Ran the authors' plot script unchanged on the A100 v4/v5 ledgers. It reproduces the published Figure 6
   (`charts/c0c6-vista/a100-figure6-rebuilt.*`).
2. Wrote each Vista round's `campaign.json` from the plan manifests and scorer outputs with `evaluation.vela_campaign`,
   which also records each run's failed executions in scorer order so the authors' `validate` can match them.
3. Labeled every failed tool call with the authors' rule labeler (`figure6_ledger.sh`), then built the ledgers with
   `implementation_ledger.py`, which calls the authors' `validate` and `derive` and writes the incident JSON and the
   counts workbook. Scientific requirement records are left out. Rule labels only, as in the published figure.
4. Ran the authors' plot script unchanged on the Vista ledgers
   (`charts/c0c6-vista/mlperf-c0-c6-implementation-contract-before-after-artifacts.*` and the tool call figure).
   Calibri is not installed on this machine, so a wrapper skips the missing font file and the text renders in the
   matplotlib default font.
5. Drew the A100 and Vista panels one above the other on a shared y axis with `compare_figure6.py`, which calls the
   authors' bar function and uses Carlito, a font with Calibri's metrics
   (`charts/c0c6-vista/mlperf-c0-c6-a100-vs-vista-*`).
6. As a separate sensitivity check, Claude Opus 5.5 reviewed every vague call (`vague_review.slurm`). The review is
   reported beside the figure and never drawn in it (`results/c0c6-vista/vague-review/`).
7. Ledgers, error files and workbooks are in `results/c0c6-vista/`, with the A100 inputs in `results/c0c6-vista/a100/`.

## Result

| Round | Prompt-Only | Skill-guided | Builder + Reproducer | All | Records |
|---|---|---|---|---|---|
| Vista Round 1 | 0.57 | 1.24 | 1.14 | 0.98 | 62 |
| Vista Round 2 | 0.05 | 0.14 | 0.10 | 0.10 | 6 |
| A100 Round 1 | 1.10 | 0.90 | 1.19 | 1.06 | 67 |
| A100 Round 2 | 0.00 | 0.05 | 0.05 | 0.03 | 2 |

After the Opus review the Vista rates are 1.52 (Round 1) and 0.14 (Round 2).

## Resolved items

- The VelaBench scripts expect the authors' directory layout (`REPO = parents[4]`, `docs/MLSys/...`). They were run
  from a copy with the expected layout, and VelaBench was not edited.
- The Calibri font is handled as in steps 4 and 5.
- The C0 Prompt-Only difference (workbook 3, published figure 2) concerns the A100 data only. The published figure is
  drawn from the archived ledger, which has 2, and the comparison uses that ledger.
