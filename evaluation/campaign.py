"""Plans and prepares the C0-C6 reproduction on Vista with the harness of DeepVela-Repro-Experiments, whose bundles,
prior-artifact staging and launcher the A100 runs used (docs/vista-c0c6-reproduction-plan.md). Run on the Vista
login node by hpc/vista/3d-unet-c0c6-repro/; `evaluation.study submit` and `reopen` then submit and reopen the plan.

    python -m evaluation.campaign plan --version 3d-unet-kits19-v1 --round 1 --conditions c0 ... --arms plain ... --trials 1 2 3 --out plan.jsonl
    python -m evaluation.campaign prepare plan.jsonl --experiments-repo DIR --python PY --profile reproduce --compute local --model ID --effort LEVEL
    python -m evaluation.campaign preferences --file docs/local-preferences.local.md --answer ANCHOR=VALUE ...

`preferences` answers the file `python -m evaluation.setup --init` created, as the walkthrough's onboarding does.
`prepare` runs the experiments repository's `evaluation.prepare` once per cell. A v2 cell finds its frozen v1 run
by arm and trial, so a v2 plan is prepared only after every v1 session has ended.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from .study import prepare_round, runs_root, write_plan

ANSWER_PLACEHOLDER = "unanswered"


class CampaignError(ValueError):
    """A plan, a prepare call or a preferences answer cannot be used as asked."""


def plan_version(version: str, round_number: int, conditions: list[str], arms: list[str],
                 trials: list[int]) -> list[dict]:
    """Every condition, arm and trial of one bundle version, trial by trial, so each trial's sessions run close
    together."""
    return [{"version": version, "condition": condition.upper(), "arm": arm, "trial": trial, "round": round_number,
             "task_id": f"{version}/{condition.lower()}", "prior_run": None, "run": None}
            for trial in trials for condition in conditions for arm in arms]


def prepare_command(python: str, profile_id: str, cell: dict, compute: str, model: str, effort: str) -> list[str]:
    if not model or not effort:
        raise CampaignError("the study's model and reasoning effort must both be given: they decide token use")
    return [python, "-m", "evaluation.prepare", profile_id, cell["task_id"], "--arm", cell["arm"],
            "--trial", str(cell["trial"]), "--compute", compute, "--autonomy", "--model", model, "--effort", effort]


def run_from_prepare_output(output: str) -> Path:
    for line in output.splitlines():
        if line.startswith("launch:"):
            return Path(line.split(":", 1)[1].strip()).parent
    raise CampaignError(f"evaluation.prepare printed no launch line: {output.strip()[-300:]!r}")


def fill_preferences(text: str, answers: dict[str, str]) -> str:
    """Replaces the first `unanswered` after each anchor, a heading or list item that starts a line."""
    for anchor, value in answers.items():
        start = next((i for i in range(len(text)) if text.startswith(anchor, i) and (i == 0 or text[i - 1] == "\n")),
                     None)
        if start is None:
            raise CampaignError(f"the preferences template has no line starting {anchor!r}")
        following = text.find("\n## ", start + 1)
        following = len(text) if following == -1 else following
        next_item = text.find("\n- ", start + 1) if anchor.startswith("- ") else -1
        end = following if next_item == -1 else min(following, next_item)
        position = text.find(ANSWER_PLACEHOLDER, start, end)
        if position == -1:
            raise CampaignError(f"{anchor!r} is already answered")
        text = text[:position] + value + text[position + len(ANSWER_PLACEHOLDER):]
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    plan = steps.add_parser("plan")
    plan.add_argument("--version", required=True)
    plan.add_argument("--round", type=int, required=True)
    plan.add_argument("--conditions", nargs="+", required=True)
    plan.add_argument("--arms", nargs="+", required=True)
    plan.add_argument("--trials", nargs="+", type=int, required=True)
    plan.add_argument("--out", type=Path, required=True)
    prep = steps.add_parser("prepare")
    prep.add_argument("plan", type=Path)
    prep.add_argument("--experiments-repo", type=Path, required=True)
    prep.add_argument("--python", required=True)
    prep.add_argument("--profile", required=True)
    prep.add_argument("--compute", required=True)
    prep.add_argument("--model", required=True)
    prep.add_argument("--effort", required=True)
    prefs = steps.add_parser("preferences")
    prefs.add_argument("--file", type=Path, required=True)
    prefs.add_argument("--answer", action="append", default=[], help="ANCHOR=VALUE; repeatable")
    args = parser.parse_args()
    if args.step == "plan":
        if args.out.exists():
            raise SystemExit(f"{args.out} exists: a plan is written once, and `prepare` and `submit` resume from it")
        cells = plan_version(args.version, args.round, args.conditions, args.arms, args.trials)
        write_plan(args.out, cells)
        print(f"{len(cells)} sessions planned -> {args.out}")
    elif args.step == "prepare":
        root = runs_root()

        def prepare_cell(cell: dict) -> Path:
            command = prepare_command(args.python, args.profile, cell, args.compute, args.model, args.effort)
            result = subprocess.run(command, cwd=args.experiments_repo, capture_output=True, text=True,
                                    env=os.environ.copy(), check=False)
            if result.returncode != 0:
                raise CampaignError(f"evaluation.prepare failed for {cell['task_id']} {cell['arm']} trial "
                                    f"{cell['trial']}: {(result.stderr or result.stdout).strip()[-500:]}")
            return run_from_prepare_output(result.stdout).resolve()

        cells = prepare_round(args.plan, prepare_cell, root)
        print(f"{len(cells)} sessions prepared in {args.plan}")
    else:
        answers = dict(item.split("=", 1) for item in args.answer)
        args.file.write_text(fill_preferences(args.file.read_text(), answers))
        print(f"{len(answers)} answers -> {args.file}")


if __name__ == "__main__":
    main()
