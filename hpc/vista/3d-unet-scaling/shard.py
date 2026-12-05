"""Splits the preprocessed KiTS19 inference cases across ranks and merges the ranks' LoadGen accuracy logs.

    python shard.py split --source PRE --ranks N --rank R --target RANK_DATA
    python shard.py merge --source PRE --ranks N --run-dir RUN --out merged.json

Cases are balanced by preprocessed voxel count, largest first onto the least loaded rank. Each rank sees a
preprocessed view holding only its cases, so the reference QSL and run.py run unchanged. The merge maps every rank's
qsl_idx back to the full file list, so the reference accuracy_kits.py evaluates the merged log unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
from pathlib import Path

PREPROCESSED_INDEX = "preprocessed_files.pkl"
ACCURACY_LOG = "mlperf_log_accuracy.json"


def case_sizes(content: dict) -> dict[str, int]:
    return {case: math.prod(aux["image_shape"]) for case, aux in content["cases"].items()}


def balanced_shards(sizes: dict[str, int], file_list: list[str], ranks: int) -> list[list[str]]:
    if not 1 <= ranks <= len(file_list):
        raise ValueError(f"{ranks} ranks for {len(file_list)} cases")
    loads, members = [0] * ranks, [set() for _ in range(ranks)]
    for case in sorted(file_list, key=lambda c: (-sizes[c], file_list.index(c))):
        rank = min(range(ranks), key=lambda r: (loads[r], r))
        loads[rank] += sizes[case]
        members[rank].add(case)
    return [[case for case in file_list if case in member] for member in members]


def read_index(source: Path) -> dict:
    with open(source / PREPROCESSED_INDEX, "rb") as f:
        return pickle.load(f)


def shards_for(source: Path, ranks: int) -> list[list[str]]:
    content = read_index(source)
    return balanced_shards(case_sizes(content), list(content["file_list"]), ranks)


def write_rank_view(source: Path, target: Path, cases: list[str]) -> None:
    content = read_index(source)
    (target / "nifti").mkdir(parents=True, exist_ok=True)
    for case in cases:
        for link, real in ((target / f"{case}.pkl", source / f"{case}.pkl"),
                           (target / "nifti" / case, source / "nifti" / case)):
            if not link.exists():
                os.symlink(real.resolve(), link)
    with open(target / PREPROCESSED_INDEX, "wb") as f:
        pickle.dump({"file_list": list(cases), "cases": {c: content["cases"][c] for c in cases}}, f)


def merge_logs(rank_logs: list[tuple[list[str], list[dict]]], file_list: list[str]) -> list[dict]:
    position = {case: index for index, case in enumerate(file_list)}
    merged, seen = [], set()
    for rank_files, entries in rank_logs:
        for entry in entries:
            case = rank_files[entry["qsl_idx"]]
            if case in seen:
                raise ValueError(f"{case} is logged by more than one rank")
            seen.add(case)
            merged.append({**entry, "seq_id": len(merged), "qsl_idx": position[case]})
    missing = set(file_list) - seen
    if missing:
        raise ValueError(f"no rank logged {sorted(missing)}")
    return merged


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split")
    split.add_argument("--rank", type=int, required=True)
    split.add_argument("--target", type=Path, required=True)
    merge = commands.add_parser("merge")
    merge.add_argument("--run-dir", type=Path, required=True)
    merge.add_argument("--out", type=Path, required=True)
    merge.add_argument("--rank-dir", default="rank{rank}")
    for command in (split, merge):
        command.add_argument("--source", type=Path, required=True)
        command.add_argument("--ranks", type=int, required=True)
    args = parser.parse_args(argv)
    shards = shards_for(args.source, args.ranks)
    if args.command == "split":
        write_rank_view(args.source, args.target, shards[args.rank])
        print(f"rank {args.rank} of {args.ranks}: {len(shards[args.rank])} cases")
        return
    rank_logs = []
    for rank, cases in enumerate(shards):
        rank_dir = args.run_dir / args.rank_dir.format(rank=rank)
        rank_files = read_index(rank_dir / "data")["file_list"]
        if rank_files != cases:
            raise ValueError(f"rank {rank} ran {rank_files}, its shard is {cases}")
        rank_logs.append((rank_files, json.loads((rank_dir / ACCURACY_LOG).read_text())))
    merged = merge_logs(rank_logs, list(read_index(args.source)["file_list"]))
    args.out.write_text(json.dumps(merged))
    sizes = case_sizes(read_index(args.source))
    (args.run_dir / "shards.json").write_text(json.dumps(
        {"shards": shards, "voxels": [sum(sizes[c] for c in s) for s in shards]}, indent=2) + "\n")
    print(f"merged {len(merged)} predictions from {args.ranks} ranks -> {args.out}")


if __name__ == "__main__":
    main()
