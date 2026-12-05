# Data-parallel scaling of the 3D U-Net reproduction on Vista

Goal: a paper section measuring how the reproduced MLPerf 3D U-Net KiTS19 Offline accuracy run scales when its cases
are split across GH200 nodes, with the reference evaluator unchanged and the reference Dice preserved.

## Workload

- Reference: MLPerf Inference 3D U-Net, commit 3fbc3299, PyTorch backend, Offline scenario, accuracy mode, fp32
  `3dunet_kits19_pytorch.ptc`, 43 KiTS19 inference cases (case_00400 excluded as the duplicate of case_00185).
- Environment: our documented Vista reproduction in `hpc/vista/3d-unet-kits19` (image `nvcr.io/nvidia/pytorch:24.04-py3`
  as a SIF, the pinned venv, the LoadGen build and the preprocessed data under `$SCRATCH/mlperf-3dunet`), reused for
  every scaling run so that only the node count changes. Its single-node mean Dice is 0.86167. An agent session's
  workspace was not used, because each session builds its own environment and the scaling result should not depend
  on one session's choices.
- One rank per node, one GH200 per rank.

## Design

| Run | What each rank gets | Question |
|---|---|---|
| Strong scaling | a 1/N share of the 43 cases, balanced by voxel count (largest first onto the least loaded rank) | how much faster the full evaluation finishes |
| Weak scaling | the full 43 cases | whether per-rank throughput holds as nodes are added |

N = 1, 2, 4, 8, 16 nodes (1 and 2 always included).

Per rank: a preprocessed view holding only its cases (links into the shared preprocessed data), LoadGen Offline
accuracy on that view with the unchanged `run.py`, and its own `mlperf_log_accuracy.json`. After all ranks end, the
batch script maps each rank's `qsl_idx` back to the full file list, merges the logs and runs the unchanged
`accuracy_kits.py`. Strong-scaling mean Dice must equal the single-node 0.86167, and any difference stops the sweep.
Weak scaling evaluates rank 0's log.

Preprocessing is done once (54 s on gg) and is not part of the timed run. MLPerf does not time it, and every rank
reads the same preprocessed cases.

## Measurements

- End-to-end wall time, split into preprocessing, inference and evaluation.
- Per-rank inference time and load imbalance (max over mean).
- Samples per second, speedup S(N) = T(1)/T(N), efficiency S(N)/N.
- GPU power, memory and utilization sampled every 5 s.

## Protocol

One warm-up and four measured executions per N, reporting mean and sample standard deviation, using the experiments
repository's `benchmark-runner` skill scripts for timing and profiling. All valid executions are kept.

One Slurm job per (mode, N) runs the warm-up and the four measured executions back to back in the same allocation,
so all five share the nodes and the warm-up absorbs cold file and container caches.

## Implementation (`hpc/vista/3d-unet-scaling/`)

| File | Role |
|---|---|
| `shard.py` | voxel-balanced shards, the per-rank preprocessed view, the merge of rank logs (tests in `tests/test_scaling_shard.py`) |
| `workload.conf` | the `benchmark-runner` configuration for one rank: shard view, then `run_with_device.py` in the container |
| `rank.sh` | one `srun` task: GPU sampling every 5 s, the skill's `run_plain.sh`, rank wall time |
| `scaling.slurm` | the executions of one (mode, N): ranks, merge, evaluator, Dice gate, a row of `executions.tsv` |
| `sweep.sh` | submits N in {1, 2, 4, 8, 16} for strong and weak, refusing a node list without 1 and 2 |
| `stage.sh` | copies this directory to `$SCRATCH/mlperf-3dunet/scaling-scripts` |

`executions.tsv` columns: mode, nodes, job, execution, warmup, wall, ranks, merge and evaluation seconds, mean,
kidney and tumor Dice, valid. Per-rank times are in each `plain-rank<R>/rank_time.json`, GPU samples in `gpu.csv`.
Accuracy logs (2.8 GB each) are deleted after evaluation, keeping their sha256.

Results in `results/3d-unet-scaling/`, charts in `charts/3d-unet-scaling/`.

## Scope decided

The section measures the workload: we implement the data parallelism above (decided 2026-12-04).

## What to expect

A single node runs inference in about 75 s and evaluation in about 36 s. Evaluation of the merged log stays serial,
and each rank pays container start and model load, so strong-scaling speedup will flatten early. That limit is part
of the result, reported with the per-phase split.
