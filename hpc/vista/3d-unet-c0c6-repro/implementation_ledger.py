"""Writes the implementation-contract incident ledger and the counts workbook for one Vista round, with the VelaBench
MLPerf C0-C6 functions, for the Figure 6 plot and the resource table.

    python implementation_ledger.py --vela-scripts VELA/docs/MLSys/archive/scripts --version v1

Records come from the authors' validate and derive on the rule-labelled errors. Scientific requirement records are
left out: the authors' 3D U-Net settlement encodes the A100 review's conclusions, so a Vista settlement needs its own
review and belongs to a separate table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vela-scripts", type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.vela_scripts))
    import mlperf_c0_c6_ledger as ledger
    from mlperf_trace_calls import observing_calls, tool_calls, waiting_calls
    from openpyxl import Workbook

    study, version = "3d-unet-kits19", args.version
    campaign = ledger.campaign(study, version)
    runs = {(r["condition"], r["arm"], r["trial"]): r for r in campaign["runs"]}
    traces = {key: ledger.canonical_trace(run) for key, run in runs.items()}
    errors = ledger.load_errors(version, study)["errors"]
    failures = {key: ledger.campaign_failures(run) for key, run in runs.items()}
    ledger.validate(errors, traces, campaign_failures=failures, study=study)
    cases, exclusions = ledger.derive(errors, version.upper(), [])
    for case in cases:
        case.pop("_errors", None)
    incidents = ledger.artifact_path(study, version, "ledger")
    incidents.write_text(json.dumps({
        "study": f"MLPerf 3D U-Net reference masking on Vista GH200, round {version}",
        "unit": "One Implementation record per (session, root cause).",
        "implementation_categories": ledger.J_CATEGORIES, "scientific_categories": [],
        "cases": cases, "unattributed_exclusions": exclusions,
        "campaign": str(campaign["paths"][0])}, indent=2) + "\n")

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Run counts"
    sheet.append(["Condition", "Method", "Trial", "Canonical trace", "Tool calls", "Observing calls",
                  "Calls excluding observing", "Calls excluding waits"])
    for (condition, arm, trial), trace in sorted(traces.items()):
        path = Path(trace)
        calls = len(tool_calls(path))
        observing = len(observing_calls(path))
        sheet.append([condition, ledger.METHOD[arm], trial, trace, calls, observing, calls - observing,
                      calls - len(waiting_calls(path))])
    counts = incidents.parents[3] / "reports" / f"mlperf-c0-c6-counts-{version}.xlsx"
    counts.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(counts)
    implementation = sum(c["category"] in ledger.J_CATEGORIES for c in cases)
    print(f"{version}: {len(errors)} failed calls, {implementation} implementation records, "
          f"{len(exclusions)} exclusions -> {incidents}, {counts}")


if __name__ == "__main__":
    main()
