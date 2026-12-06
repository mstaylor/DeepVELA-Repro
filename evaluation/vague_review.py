"""Resolves rule-labelled vague failures with a judge, as a sensitivity check reported beside Figure 6.

    python -m evaluation.vague_review --errors mlperf-c0-c6-errors-v1.json --taxonomy dataset/failure_taxonomy \
        --vela-scripts VELA/archive/scripts --model claude-opus-5-5 --out reviewed-v1.json --summary summary-v1.json

The published 3D U-Net figure counts rule labels only, and vague calls are not counted. This review shows each vague
call, with the calls after it, to the judge, which names one closed root cause and quotes the line it rests on. An
unknown cause, a quote not found in the shown calls, or no answer keeps the call vague. Decisions are written after
every call, so a rerun asks only what is still undecided. The summary counts records with and without the review.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Callable

OUTPUT_LIMIT = 6000
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["root_cause", "quote", "reason"],
          "properties": {"root_cause": {"type": "string"}, "quote": {"type": "string"}, "reason": {"type": "string"}}}


def load_root_causes(taxonomy: Path) -> dict[str, dict]:
    with open(taxonomy / "root_causes.csv") as f:
        return {row["root_cause"]: row for row in csv.DictReader(f)}


def review_prompt(error: dict, calls: list[dict], roots: dict[str, dict], following: int = 4) -> tuple[str, str]:
    shown = [c for c in calls if error["ordinal"] <= c["ordinal"] <= error["ordinal"] + following]
    context = "\n\n".join(f"call {c['ordinal']} input:\n{c['input']}\ncall {c['ordinal']} output:\n"
                          f"{c['output'][-OUTPUT_LIMIT:]}" for c in shown)
    catalogue = "\n".join(f"- {name} (cause {row['cause']}): {row['definition']} "
                          f"{row.get('decision_test', '')}".rstrip() for name, row in roots.items())
    prompt = (
        "A coding agent was reproducing the MLPerf 3D U-Net KiTS19 benchmark. Call "
        f"{error['ordinal']} below failed, and a rule-based labeler could not tell why. Read that call and the calls "
        "after it, then name the root cause of the failure of that call from this closed list, or `vague` if the "
        "shown text does not show the cause.\n\n"
        f"Root causes:\n{catalogue}\n\n"
        "Answer with root_cause (a name from the list), quote (an exact line copied from the calls shown, the one "
        "your decision rests on) and reason (one sentence).\n\n"
        f"Calls:\n{context}\n")
    return prompt, context


def decide(answer: dict | None, context: str, roots: dict[str, dict]) -> dict:
    vague = {"root_cause": "vague", "quote": "", "reason": "", "resolved": False}
    if not isinstance(answer, dict):
        return vague
    root, quote = answer.get("root_cause"), (answer.get("quote") or "").strip()
    if root not in roots or root == "vague" or not quote or quote not in context:
        return {**vague, "reason": str(answer.get("reason", ""))}
    return {"root_cause": root, "quote": quote, "reason": str(answer.get("reason", "")), "resolved": True}


def review(errors: list[dict], calls_for: Callable[[str], list[dict]], ask: Callable[[str], dict | None],
           roots: dict[str, dict] | None = None, done: dict | None = None,
           save: Callable[[dict], None] = lambda decisions: None) -> dict:
    decisions = dict(done or {})
    for error in errors:
        if error["root_cause"] != "vague" or error["id"] in decisions:
            continue
        prompt, context = review_prompt(error, calls_for(error["trace"]), roots or {})
        decisions[error["id"]] = decide(ask(prompt), context, roots or {})
        save(decisions)
    return decisions


def counted_records(errors: list[dict], roots: dict[str, dict], reviewed: dict | None = None) -> set[tuple]:
    records = set()
    for error in errors:
        root = (reviewed or {}).get(error["id"], {}).get("root_cause", error["root_cause"])
        row = roots[root]
        if row["cause"] == "Agent" and error["activity"] == "Reproduction" and row["counted"] == "yes":
            records.add((error["condition"], error["arm"], error["trial"], root))
    return records


def summarize(errors: list[dict], roots: dict[str, dict], reviewed: dict, sessions: int) -> dict:
    vague = [e for e in errors if e["root_cause"] == "vague"]
    before, after = counted_records(errors, roots), counted_records(errors, roots, reviewed)
    by_cell = {}
    for label, records in (("rule", before), ("reviewed", after)):
        for condition, arm, _, _ in records:
            by_cell.setdefault(f"{condition} {arm}", {"rule": 0, "reviewed": 0})[label] += 1
    resolved = [d for d in reviewed.values() if d["resolved"]]
    return {"sessions": sessions, "failed_calls": len(errors), "vague_calls": len(vague),
            "resolved_by_review": len(resolved),
            "resolved_root_causes": {r: sum(d["root_cause"] == r for d in resolved)
                                     for r in sorted({d["root_cause"] for d in resolved})},
            "records_rule": len(before), "records_reviewed": len(after),
            "per_session_rule": len(before) / sessions, "per_session_reviewed": len(after) / sessions,
            "by_cell": dict(sorted(by_cell.items()))}


def claude_judge(model: str, schema: dict = SCHEMA) -> Callable[[str], dict | None]:
    def ask(prompt: str) -> dict | None:
        done = subprocess.run(["claude", "-p", "--model", model, "--no-session-persistence", "--tools", "",
                               "--output-format", "json", "--json-schema", json.dumps(schema)],
                              input=prompt, capture_output=True, text=True, timeout=600)
        try:
            envelope = json.loads(done.stdout)
        except json.JSONDecodeError:
            return None
        if model not in envelope.get("modelUsage", {}):
            raise RuntimeError(f"review was not answered by {model}: {sorted(envelope.get('modelUsage', {}))}")
        return envelope.get("structured_output")
    return ask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--errors", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True)
    parser.add_argument("--vela-scripts", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sessions", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.vela_scripts))
    from mlperf_trace_calls import tool_calls
    roots = load_root_causes(args.taxonomy)
    errors = json.loads(args.errors.read_text())["errors"]
    done = json.loads(args.out.read_text()) if args.out.exists() else {}
    traces: dict[str, list[dict]] = {}
    def calls_for(trace: str) -> list[dict]:
        if trace not in traces:
            traces[trace] = tool_calls(Path(trace))
        return traces[trace]
    def save(decisions: dict) -> None:
        args.out.write_text(json.dumps(decisions, indent=2) + "\n")
    reviewed = review(errors, calls_for, claude_judge(args.model), roots, done, save)
    save(reviewed)
    summary = summarize(errors, roots, reviewed, args.sessions)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_cell"}, indent=2))


if __name__ == "__main__":
    main()
