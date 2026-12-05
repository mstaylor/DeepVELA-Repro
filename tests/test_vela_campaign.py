"""evaluation.vela_campaign writes the campaign.json the VelaBench error-ledger scripts read."""

import json

import pytest

from evaluation.vela_campaign import CampaignIncomplete, build_campaign


def finished_run(runs_root, run, success=True, scored=True, executions=()):
    root = runs_root / run
    (root / "ws").mkdir(parents=True)
    (root / "session.json").write_text(json.dumps({"exit_code": 0}))
    (root / "ws" / "report.json").write_text(json.dumps({"3d-unet": {"mean": "0.86168"}}))
    if scored:
        (root / "evaluation").mkdir()
        (root / "evaluation" / "evaluation.json").write_text(
            json.dumps({"target_success_rate": 1.0 if success else 0.0}))
        (root / "evaluation" / "executions.jsonl").write_text("".join(json.dumps(e) + "\n" for e in executions))
    return root


def manifest(path, entries):
    path.write_text("".join(json.dumps(e) + "\n" for e in entries))
    return path


def entry(condition, arm, trial, run):
    return {"version": "3d-unet-kits19-v1", "condition": condition, "arm": arm, "trial": trial, "round": 1,
            "task_id": f"3d-unet-kits19-v1/{condition.lower()}", "prior_run": None, "run": run, "job_id": "1.1"}


def test_each_manifest_entry_becomes_one_run_with_its_outcome_and_report(tmp_path):
    runs = tmp_path / "runs"
    root = finished_run(runs, "v1/c0/plain-a")
    finished_run(runs, "v1/c2/skill-b", success=False)
    path = manifest(tmp_path / "m.jsonl", [entry("C0", "plain", 1, "v1/c0/plain-a"),
                                           entry("C2", "skill", 3, "v1/c2/skill-b")])
    campaign = build_campaign([path], runs, expected=2)
    assert campaign["runs"][0] == {"condition": "C0", "arm": "plain", "trial": 1, "run_root": str(root),
                                   "status": "done", "outcome": "pass",
                                   "report": {"3d-unet": {"mean": "0.86168"}}, "failures": []}
    assert campaign["runs"][1]["outcome"] == "fail"


def test_manifests_of_several_stages_are_combined(tmp_path):
    runs = tmp_path / "runs"
    finished_run(runs, "v1/c0/plain-a")
    finished_run(runs, "v1/c0/plain-b")
    first = manifest(tmp_path / "t1.jsonl", [entry("C0", "plain", 1, "v1/c0/plain-a")])
    later = manifest(tmp_path / "t23.jsonl", [entry("C0", "plain", 2, "v1/c0/plain-b")])
    assert [r["trial"] for r in build_campaign([first, later], runs, expected=2)["runs"]] == [1, 2]


def test_an_unscored_run_means_the_campaign_is_not_ready(tmp_path):
    runs = tmp_path / "runs"
    finished_run(runs, "v1/c0/plain-a", scored=False)
    path = manifest(tmp_path / "m.jsonl", [entry("C0", "plain", 1, "v1/c0/plain-a")])
    with pytest.raises(CampaignIncomplete):
        build_campaign([path], runs, expected=1)


def test_a_missing_cell_means_the_campaign_is_not_ready(tmp_path):
    runs = tmp_path / "runs"
    finished_run(runs, "v1/c0/plain-a")
    path = manifest(tmp_path / "m.jsonl", [entry("C0", "plain", 1, "v1/c0/plain-a")])
    with pytest.raises(CampaignIncomplete):
        build_campaign([path], runs, expected=63)


def test_a_cell_recorded_twice_is_refused(tmp_path):
    runs = tmp_path / "runs"
    finished_run(runs, "v1/c0/plain-a")
    finished_run(runs, "v1/c0/plain-b")
    path = manifest(tmp_path / "m.jsonl", [entry("C0", "plain", 1, "v1/c0/plain-a"),
                                           entry("C0", "plain", 1, "v1/c0/plain-b")])
    with pytest.raises(CampaignIncomplete):
        build_campaign([path], runs, expected=2)


def test_each_run_lists_its_failed_executions_in_scorer_order_without_other_executions(tmp_path):
    runs = tmp_path / "runs"
    executions = [{"command": "ls", "outcome": "exit_zero"},
                  {"command": "./reproduce.sh", "outcome": "exit_nonzero", "output": "Traceback"},
                  {"command": "python run.py", "outcome": "answer_nonzero"},
                  {"command": "uv sync --offline", "outcome": "exit_nonzero", "output": "error"}]
    finished_run(runs, "v1/c5/plain-a", executions=executions)
    path = manifest(tmp_path / "m.jsonl", [entry("C5", "plain", 1, "v1/c5/plain-a")])
    run = build_campaign([path], runs, expected=1)["runs"][0]
    assert run["failures"] == [executions[1], executions[3]]
