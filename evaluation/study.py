"""Plans, prepares and submits one round of the token study (docs/vista-3d-unet-token-study-plan.md, Phases 3 and 6).
Run on the Vista login node by hpc/vista/3d-unet-token-study/submit_round.sh, which only prepares workspaces and
calls sbatch and squeue; every agent session runs in a compute-node job.

    python -m evaluation.study plan --round 1 --conditions c0 ... --arms plain ... --trials 1 2 3 --task-id-pattern P --out plan.jsonl
    python -m evaluation.study plan --round 2 --prior-manifest round-1.jsonl --out plan.jsonl
    python -m evaluation.study prepare plan.jsonl --compute local [--model ID] [--prior-exclude PATTERN ...]
    python -m evaluation.study submit plan.jsonl --manifest round-1.jsonl --script session.slurm --account A --partition P --time T --max-submitted N --poll-seconds S
    python -m evaluation.study pool plan.jsonl --manifest round-1.jsonl --script session.slurm --slots N --poll-seconds S --session-seconds C --budget-seconds B
    python -m evaluation.study reopen plan.jsonl --manifest round-1.jsonl --margin-seconds M --fallback-seconds F

Each step is resumable: `prepare` records each run in the plan as soon as it exists, and `submit` appends each job to
the manifest as soon as sbatch returns, so rerunning a step continues where it stopped. The manifest is the input of
evaluation.traces.
"""

from __future__ import annotations

import argparse
import fcntl
import getpass
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Iterable

from .prepare import prepare
from .traces import harness_log, read_jsonl, usage_limited

RESET_TIME_PATTERN = re.compile(r"try again at (\d{1,2}:\d{2}\s*[AP]M)", re.I)
PAST_RESET_GRACE = timedelta(hours=1)


class StudyError(ValueError):
    """A plan or manifest cannot drive the round as asked."""


def read_plan(path: Path) -> list[dict]:
    return read_jsonl(path) if path.is_file() else []


def write_plan(path: Path, cells: Iterable[dict]) -> None:
    staging = path.with_suffix(path.suffix + ".tmp")
    staging.write_text("".join(json.dumps(cell) + "\n" for cell in cells))
    staging.replace(path)


def plan_round(round_number: int, conditions: list[str], arms: list[str], trials: list[int], task_id_pattern: str,
               prior_manifest: list[dict] | None = None) -> list[dict]:
    """Round one crosses conditions, arms and trials, trial by trial, so each trial's sessions run close together.
    Later rounds repeat every session of the prior manifest, starting from that session's workspace."""
    if round_number > 1:
        if not prior_manifest:
            raise StudyError(f"round {round_number} repeats a prior round's sessions: pass its manifest")
        return [{"condition": e["condition"], "arm": e["arm"], "trial": e["trial"], "round": round_number,
                 "task_id": e["task_id"], "prior_run": e["run"], "run": None} for e in prior_manifest]
    return [{"condition": condition.upper(), "arm": arm, "trial": trial, "round": round_number,
             "task_id": task_id_pattern.format(condition=condition.lower()), "prior_run": None, "run": None}
            for trial in trials for condition in conditions for arm in arms]


def prepare_round(plan_path: Path, prepare_cell: Callable[[dict], Path], runs_root: Path) -> list[dict]:
    cells = read_plan(plan_path)
    for cell in cells:
        if cell["run"] is None:
            cell["run"] = prepare_cell(cell).relative_to(runs_root).as_posix()
            write_plan(plan_path, cells)
    return cells


def check_prior_finished(runs_root: Path, cell: dict) -> None:
    """A round two workspace copies its round one workspace, so that session must have ended first."""
    if cell.get("prior_run") and not (runs_root / cell["prior_run"] / "session.json").is_file():
        raise StudyError(f"{cell['prior_run']} has not finished: prepare round {cell.get('round')} after round one ends")


def feed(cells: list[dict], manifest_path: Path, submit: Callable[[dict], str], queued: Callable[[], int],
         max_submitted: int, poll_seconds: float, sleep: Callable[[float], None] = time.sleep) -> list[dict]:
    """Submits each prepared cell not yet in the manifest, keeping at most max_submitted of the user's jobs queued."""
    unprepared = [cell for cell in cells if not cell.get("run")]
    if unprepared:
        raise StudyError(f"{len(unprepared)} cells have no run: run `prepare` on the plan first")
    done = {entry["run"] for entry in read_plan(manifest_path)}
    entries = []
    for cell in cells:
        if cell["run"] in done:
            continue
        while queued() >= max_submitted:
            sleep(poll_seconds)
        entry = {**cell, "job_id": submit(cell)}
        with manifest_path.open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
        entries.append(entry)
    return entries


def run_pool(cells: list[dict], manifest_path: Path, start: Callable[[dict], "subprocess.Popen"], job_id: str,
             slots: int, poll_seconds: float, session_seconds: float, budget_seconds: float,
             clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
             limited: Callable[[dict], bool] = lambda cell: False) -> list[dict]:
    """Runs prepared cells as concurrent sessions inside one job, at most `slots` at once in plan order, as the
    A100 study shared one GPU among its sessions. A session is started only if its cap fits in the job's remaining
    time, and none once a finished session shows the usage limit; the cells left over stay out of the manifest.
    Pools sharing a plan claim each cell under a lock on the manifest, so no cell starts twice."""
    unprepared = [cell for cell in cells if not cell.get("run")]
    if unprepared:
        raise StudyError(f"{len(unprepared)} cells have no run: run `prepare` on the plan first")
    started_at = clock()
    running: list[tuple[dict, subprocess.Popen]] = []
    entries = []
    stop = False

    def reap() -> None:
        nonlocal stop
        still = []
        for cell, session in running:
            if session.poll() is None:
                still.append((cell, session))
            elif limited(cell):
                stop = True
        running[:] = still

    def claim(cell: dict) -> dict | None:
        with manifest_path.with_name(manifest_path.name + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if cell["run"] in {entry["run"] for entry in read_plan(manifest_path)}:
                return None
            entry = {**cell, "job_id": f"{job_id}.{len(entries) + 1}"}
            with manifest_path.open("a") as handle:
                handle.write(json.dumps(entry) + "\n")
            return entry

    for cell in cells:
        if cell["run"] in {entry["run"] for entry in read_plan(manifest_path)}:
            continue
        reap()
        while len(running) >= slots and not stop:
            sleep(poll_seconds)
            reap()
        if stop or clock() - started_at + session_seconds > budget_seconds:
            break
        entry = claim(cell)
        if entry is None:
            continue
        entries.append(entry)
        running.append((cell, start(cell)))
    while running:
        sleep(poll_seconds)
        reap()
    return entries


def local_starter(script: Path, runs_root: Path) -> Callable[[dict], subprocess.Popen]:
    def start(cell: dict) -> subprocess.Popen:
        run = runs_root / cell["run"]
        with (run / "session.out").open("w") as log:
            return subprocess.Popen(["bash", str(script)], env={**os.environ, "RUN": str(run)}, stdout=log,
                                    stderr=subprocess.STDOUT)
    return start


def seconds_until_reset(log: str, now: datetime, margin_seconds: float, fallback_seconds: float) -> float:
    """The harness names the clock time its usage limit resets; a time long past already names the next day's."""
    match = RESET_TIME_PATTERN.search(log)
    if not match:
        return fallback_seconds
    clock = datetime.strptime(" ".join(match.group(1).upper().split()).replace(" ", ""), "%I:%M%p").time()
    reset = datetime.combine(now.date(), clock)
    if reset < now - PAST_RESET_GRACE:
        reset += timedelta(days=1)
    return max(0.0, (reset - now).total_seconds()) + margin_seconds


def set_aside(run: Path) -> Path:
    replaced = run.parent.with_name(run.parent.name + "_replaced")
    replaced.mkdir(exist_ok=True)
    target = replaced / run.name
    suffix = 1
    while target.exists():
        suffix += 1
        target = replaced / f"{run.name}-{suffix}"
    shutil.move(str(run), str(target))
    return target


def reopen_limited(plan_path: Path, manifest_path: Path, runs_root: Path, now: datetime, margin_seconds: float,
                   fallback_seconds: float) -> dict:
    """Once every submitted session has ended, sets aside each one the harness plan's usage limit cut short and
    reopens its cell, so `prepare` and `submit` run it again after the limit resets. A session that ended non-zero
    on its own is a study result and stays."""
    cells = read_plan(plan_path)
    submitted = {entry["run"] for entry in read_plan(manifest_path)}
    if any(not cell.get("run") or cell["run"] not in submitted for cell in cells):
        return {"state": "unsubmitted", "retry_in_seconds": 0, "reopened": [], "nonzero": []}
    runs = [runs_root / cell["run"] for cell in cells]
    if any(not (run / "session.json").is_file() for run in runs):
        return {"state": "pending", "retry_in_seconds": 0, "reopened": [], "nonzero": []}
    limited = {run.relative_to(runs_root).as_posix(): run for run in runs if usage_limited(run)}
    nonzero = [run.relative_to(runs_root).as_posix() for run in runs if run.relative_to(runs_root).as_posix() not in limited
               and json.loads((run / "session.json").read_text()).get("exit_code") != 0]
    waits = [seconds_until_reset(harness_log(run), now, margin_seconds, fallback_seconds)
             for run in limited.values()]
    for run in limited.values():
        set_aside(run)
    for cell in cells:
        if cell.get("run") in limited:
            cell["run"] = None
    write_plan(plan_path, cells)
    write_plan(manifest_path, [entry for entry in read_plan(manifest_path) if entry["run"] not in limited])
    return {"state": "limited" if limited else "done", "retry_in_seconds": max(waits, default=0),
            "reopened": sorted(limited), "nonzero": nonzero}


def parse_job_id(stdout: str) -> str:
    """`sbatch --parsable` prints `id[;cluster]` as its last line; site wrappers may print a banner before it."""
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    job_id = lines[-1].split(";")[0] if lines else ""
    if not job_id.isdigit():
        raise StudyError(f"sbatch printed no job ID: {stdout.strip()[-200:]!r}")
    return job_id


def sbatch_submitter(script: Path, runs_root: Path, account: str, partition: str, wall_time: str,
                     extra: list[str]) -> Callable[[dict], str]:
    def submit(cell: dict) -> str:
        run = runs_root / cell["run"]
        name = f"dv-{cell['condition']}-{cell['arm']}-t{cell['trial']}-r{cell['round']}"
        command = ["sbatch", "--parsable", f"--account={account}", f"--partition={partition}", f"--time={wall_time}",
                   f"--job-name={name}", f"--output={run}/slurm-%j.out", f"--export=ALL,RUN={run}", *extra, str(script)]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise StudyError(f"sbatch failed for {cell['run']}: {result.stderr.strip()}")
        return parse_job_id(result.stdout)
    return submit


def squeue_counter(partition: str) -> Callable[[], int]:
    def queued() -> int:
        result = subprocess.run(["squeue", "-h", "-u", getpass.getuser(), "-p", partition, "-o", "%i"],
                                capture_output=True, text=True, check=True)
        return len(result.stdout.split())
    return queued


def runs_root() -> Path:
    root = os.environ.get("REPRODUCTION_RUNS_DIR")
    if not root:
        raise StudyError("REPRODUCTION_RUNS_DIR is not set")
    return Path(root).expanduser().resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    plan = steps.add_parser("plan")
    plan.add_argument("--round", type=int, required=True)
    plan.add_argument("--conditions", nargs="*", default=[])
    plan.add_argument("--arms", nargs="*", default=[])
    plan.add_argument("--trials", nargs="*", type=int, default=[])
    plan.add_argument("--task-id-pattern", default="{condition}")
    plan.add_argument("--prior-manifest", type=Path)
    plan.add_argument("--out", type=Path, required=True)
    prep = steps.add_parser("prepare")
    prep.add_argument("plan", type=Path)
    prep.add_argument("--compute", required=True)
    prep.add_argument("--model")
    prep.add_argument("--prior-exclude", action="append", default=[])
    sub = steps.add_parser("submit")
    sub.add_argument("plan", type=Path)
    sub.add_argument("--manifest", type=Path, required=True)
    sub.add_argument("--script", type=Path, required=True)
    sub.add_argument("--account", required=True)
    sub.add_argument("--partition", required=True)
    sub.add_argument("--time", required=True)
    sub.add_argument("--max-submitted", type=int, required=True)
    sub.add_argument("--poll-seconds", type=float, required=True)
    sub.add_argument("--sbatch-arg", action="append", default=[])
    pooled = steps.add_parser("pool")
    pooled.add_argument("plan", type=Path)
    pooled.add_argument("--manifest", type=Path, required=True)
    pooled.add_argument("--script", type=Path, required=True)
    pooled.add_argument("--slots", type=int, required=True)
    pooled.add_argument("--poll-seconds", type=float, required=True)
    pooled.add_argument("--session-seconds", type=float, required=True)
    pooled.add_argument("--budget-seconds", type=float, required=True)
    again = steps.add_parser("reopen")
    again.add_argument("plan", type=Path)
    again.add_argument("--manifest", type=Path, required=True)
    again.add_argument("--margin-seconds", type=float, required=True)
    again.add_argument("--fallback-seconds", type=float, required=True)
    args = parser.parse_args()
    if args.step == "plan":
        if args.out.exists():
            raise SystemExit(f"{args.out} exists: a plan is written once, and `prepare` and `submit` resume from it")
        prior = read_jsonl(args.prior_manifest) if args.prior_manifest else None
        cells = plan_round(args.round, args.conditions, args.arms, args.trials, args.task_id_pattern, prior)
        write_plan(args.out, cells)
        print(f"{len(cells)} sessions planned -> {args.out}")
    elif args.step == "prepare":
        root = runs_root()
        for cell in read_plan(args.plan):
            if cell["run"] is None:
                check_prior_finished(root, cell)
        def prepare_cell(cell: dict) -> Path:
            prior = root / cell["prior_run"] if cell["prior_run"] else None
            return prepare(cell["task_id"], cell["arm"], args.compute, True, args.model, prior, args.prior_exclude)
        cells = prepare_round(args.plan, prepare_cell, root)
        print(f"{len(cells)} sessions prepared in {args.plan}")
    elif args.step == "pool":
        root = runs_root()
        entries = run_pool(read_plan(args.plan), args.manifest, local_starter(args.script.resolve(), root),
                           os.environ.get("SLURM_JOB_ID", "local"), args.slots, args.poll_seconds,
                           args.session_seconds, args.budget_seconds,
                           limited=lambda cell: usage_limited(root / cell["run"]))
        print(f"{len(entries)} sessions run -> {args.manifest}")
    elif args.step == "reopen":
        status = reopen_limited(args.plan, args.manifest, runs_root(), datetime.now(), args.margin_seconds,
                                args.fallback_seconds)
        print(json.dumps(status))
    else:
        root = runs_root()
        submit = sbatch_submitter(args.script.resolve(), root, args.account, args.partition, args.time, args.sbatch_arg)
        entries = feed(read_plan(args.plan), args.manifest, submit, squeue_counter(args.partition),
                       args.max_submitted, args.poll_seconds)
        print(f"{len(entries)} sessions submitted -> {args.manifest}")


if __name__ == "__main__":
    main()
