from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.campaign import CampaignError, fill_preferences, plan_version, prepare_command, run_from_prepare_output

TEMPLATE = """# Local preferences

## 1. Bundle root

Recommendation: `../evaluation-profiles`.

Answer: unanswered

## 2. Runs root

Answer: unanswered

## 3. Compute and environment

### Where runs execute

Answer: unanswered

### GPU

- GPU model for runs: the one each run gets. Answer: unanswered

### Scheduler (ask only if runs go through Slurm)

- Account: unanswered

### Environment strategy

Answer: unanswered

## 4. Study

- Arms to run: `plain`. Recommendation: all three. Answer: unanswered
- Agent harness and model, the same for every arm: Claude Code or Codex. Answer: unanswered
- Help level: autonomous. Answer: unanswered

## 5. Shared cache directory

Answer: unanswered
"""


def test_a_version_plan_is_trial_major_and_names_the_bundle_task():
    cells = plan_version("3d-unet-kits19-v1", 1, ["c0", "c1"], ["plain", "skill"], [1, 2])
    assert [(c["trial"], c["condition"], c["arm"]) for c in cells[:4]] == [
        (1, "C0", "plain"), (1, "C0", "skill"), (1, "C1", "plain"), (1, "C1", "skill")]
    assert cells[0]["task_id"] == "3d-unet-kits19-v1/c0"
    assert {c["round"] for c in cells} == {1} and all(c["run"] is None for c in cells)
    assert len(cells) == 8


def test_prepare_command_passes_the_trial_model_and_effort():
    cell = {"task_id": "3d-unet-kits19-v2/c3", "arm": "builder-skill", "trial": 2}
    command = prepare_command("/venv/python", "reproduce", cell, "local", "gpt-5.6-sol", "high")
    assert command == ["/venv/python", "-m", "evaluation.prepare", "reproduce", "3d-unet-kits19-v2/c3",
                       "--arm", "builder-skill", "--trial", "2", "--compute", "local", "--autonomy",
                       "--model", "gpt-5.6-sol", "--effort", "high"]


def test_prepare_command_refuses_a_missing_effort():
    with pytest.raises(CampaignError):
        prepare_command("/venv/python", "reproduce", {"task_id": "v1/c0", "arm": "plain", "trial": 1}, "local",
                        "gpt-5.6-sol", "")


def test_the_run_directory_is_read_from_the_launch_line(tmp_path):
    output = f"workspace: {tmp_path}/r/ws\nprompt:    {tmp_path}/r/ws/prompt.md\nlaunch:    {tmp_path}/r/launch.json\n"
    assert run_from_prepare_output(output) == tmp_path / "r"
    with pytest.raises(CampaignError):
        run_from_prepare_output("workspace: x\n")


def test_preferences_fill_each_named_answer_and_leave_the_rest():
    text = fill_preferences(TEMPLATE, {
        "## 1. Bundle root": "`/scratch/b`",
        "## 2. Runs root": "`/scratch/r`",
        "### Where runs execute": "local",
        "- GPU model for runs": "NVIDIA GH200 120GB",
        "## 5. Shared cache directory": "`/work/cache`",
    })
    assert "Recommendation: `../evaluation-profiles`.\n\nAnswer: `/scratch/b`" in text
    assert "Answer: `/scratch/r`" in text and "Answer: local" in text and "Answer: `/work/cache`" in text
    assert "- GPU model for runs: the one each run gets. Answer: NVIDIA GH200 120GB" in text
    assert "- Account: unanswered" in text
    assert text.count("Answer: unanswered") == 4


def test_preferences_refuse_an_anchor_the_template_lacks():
    with pytest.raises(CampaignError):
        fill_preferences(TEMPLATE, {"## 9. Nothing": "x"})


def test_preferences_refuse_an_anchor_already_answered():
    once = fill_preferences(TEMPLATE, {"## 2. Runs root": "`/r`"})
    with pytest.raises(CampaignError):
        fill_preferences(once, {"## 2. Runs root": "`/other`"})
