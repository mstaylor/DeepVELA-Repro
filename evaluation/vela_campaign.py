"""Writes the campaign.json the VelaBench MLPerf C0-C6 error-ledger scripts read, from one round's manifests.

    python -m evaluation.vela_campaign --manifest trials-1/manifest.jsonl --manifest trials-2-3/manifest.jsonl \
        --runs-root RUNS --expected 63 --out campaign.json

Each manifest entry becomes one run with its run root, `status` done, the scorer's outcome (pass when every target
succeeded), the session's report.json and `failures`, the scorer's exit_nonzero executions in its own order, as the
authors' frozen campaigns carry them so the ledger numbers each session's failures from zero. A cell recorded twice, a run not yet scored, or fewer runs than expected
stops the build.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .traces import read_jsonl


class CampaignIncomplete(ValueError):
    """The round's runs are not all finished and scored once."""


def campaign_run(entry: dict, runs_root: Path) -> dict:
    root = runs_root / entry["run"]
    evaluation = root / "evaluation" / "evaluation.json"
    if not (root / "session.json").is_file() or not evaluation.is_file():
        raise CampaignIncomplete(f"{entry['run']} has not finished and been scored")
    report = root / "ws" / "report.json"
    executions = root / "evaluation" / "executions.jsonl"
    failures = [e for e in read_jsonl(executions) if e["outcome"] == "exit_nonzero"] if executions.is_file() else []
    success = json.loads(evaluation.read_text()).get("target_success_rate") == 1.0
    return {"condition": entry["condition"], "arm": entry["arm"], "trial": entry["trial"], "run_root": str(root),
            "status": "done", "outcome": "pass" if success else "fail",
            "report": json.loads(report.read_text()) if report.is_file() else {}, "failures": failures}


def build_campaign(manifests: list[Path], runs_root: Path, expected: int) -> dict:
    entries = [entry for path in manifests for entry in read_jsonl(path)]
    cells = [(e["condition"], e["arm"], e["trial"]) for e in entries]
    if len(set(cells)) != len(cells):
        raise CampaignIncomplete("a condition, arm and trial is recorded more than once")
    if len(cells) != expected:
        raise CampaignIncomplete(f"{len(cells)} of {expected} runs recorded")
    return {"runs": [campaign_run(entry, runs_root) for entry in entries]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--expected", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    campaign = build_campaign(args.manifest, args.runs_root.resolve(), args.expected)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(campaign, indent=2) + "\n")
    print(f"{len(campaign['runs'])} runs -> {args.out}")


if __name__ == "__main__":
    main()
