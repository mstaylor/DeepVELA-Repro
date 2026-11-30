"""evaluation.prepare builds each arm's workspace from a sealed bundle."""

import hashlib
import io
import json
import tarfile

import pytest

from evaluation import prepare as prepare_module
from evaluation.bundle import EvaluationBundleError, seal
from evaluation.prepare import prepare
from evaluation.task_prompt import load

COMMIT = load("mlperf-language-bert").repo["commit"]


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    task = tmp_path / "bundles/t"
    task.mkdir(parents=True)
    (task / "manifest.yaml").write_text(f"task_id: t\nsource_id: mlperf-language-bert\ncommit: {COMMIT}\n")
    (task / "prompt.md").write_text(f"Reproduce the synthetic task at commit {COMMIT}.\n")
    (task / "tasks.json").write_text("[]\n")
    (task / "masked.txt").write_text("No reference value stated.\n")
    with tarfile.open(task / "source.tar.gz", "w:gz") as archive:
        payload = b"synthetic pinned source\n"
        entry = tarfile.TarInfo("README.md")
        entry.size = len(payload)
        archive.addfile(entry, io.BytesIO(payload))
    monkeypatch.setenv("EVALUATION_BUNDLE_DIR", str(tmp_path / "bundles"))
    monkeypatch.setenv("REPRODUCTION_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(prepare_module, "USER_CODEX_HOME", tmp_path / "no-codex")
    seal("t")
    return task


def test_skill_arm_gets_each_harness_package(bundle):
    ws = prepare("t", "skill", compute="local") / "ws"
    claude, codex = ws / ".claude/skills/reproduce", ws / ".agents/skills/reproduce"
    assert (claude / "SKILL.md").read_text() == (prepare_module.SKILLS / "claude/reproduce/SKILL.md").read_text()
    assert (codex / "SKILL.md").read_text() == (prepare_module.SKILLS / "codex/reproduce/SKILL.md").read_text()
    assert json.loads((ws / ".claude/settings.json").read_text())["claudeMdExcludes"]
    assert (ws / "prompt.md").read_text().startswith("/reproduce\nReproduce the synthetic task")
    assert (ws / "repo/README.md").is_file()


def test_builder_arm_installs_both_skills_and_names_the_handoff(bundle):
    ws = prepare("t", "builder-skill", compute="local", autonomy=True) / "ws"
    for harness in (".claude/skills", ".agents/skills"):
        assert {p.name for p in (ws / harness).iterdir()} == {"builder-reproduce", "reproduce"}
    text = (ws / "prompt.md").read_text()
    assert text.startswith("/builder-reproduce\n") and "No human will reply" in text
    assert text.rstrip().endswith(prepare_module.BUILDER_INSTRUCTION)


def test_plain_arm_has_no_skill(bundle):
    ws = prepare("t", "plain", compute="local") / "ws"
    assert not (ws / ".claude/skills").exists() and not (ws / ".agents/skills").exists()
    assert (ws / "prompt.md").read_text().startswith("Reproduce the synthetic task")


def test_unanswered_compute_wording_refuses_launch(bundle):
    with pytest.raises(SystemExit, match=r"\{\{account\}\}"):
        prepare("t", "skill", compute="slurm")


def test_bundle_edited_after_sealing_refuses_launch(bundle):
    (bundle / "prompt.md").write_text("A different task.\n")
    with pytest.raises(EvaluationBundleError, match="changed after it was sealed"):
        prepare("t", "skill", compute="local")


def test_overlapping_roots_refuse_launch(bundle, monkeypatch):
    monkeypatch.setenv("REPRODUCTION_RUNS_DIR", str(bundle.parent / "runs"))
    with pytest.raises(SystemExit, match="overlap"):
        prepare("t", "skill", compute="local")


def test_manifest_must_match_the_record(bundle):
    (bundle / "manifest.yaml").write_text("task_id: t\nsource_id: mlperf-language-bert\ncommit: 0000\n")
    with pytest.raises(EvaluationBundleError, match="record pins"):
        seal("t")


def test_unsafe_task_id_is_refused(bundle):
    with pytest.raises(EvaluationBundleError, match="task_id"):
        prepare("../t", "skill", compute="local")


def test_codex_command_is_interactive_unless_autonomous_and_quoted(bundle, monkeypatch, tmp_path):
    monkeypatch.setenv("REPRODUCTION_RUNS_DIR", str(tmp_path / "runs with space"))
    interactive = json.loads((prepare("t", "skill", compute="local", model="m1") / "launch.json").read_text())
    autonomous = json.loads((prepare("t", "plain", compute="local", autonomy=True) / "launch.json").read_text())
    assert " exec " not in interactive["codex_command"] and "-m m1" in interactive["codex_command"]
    assert interactive["model"] == "m1"
    assert " exec " in autonomous["codex_command"] and "'" in autonomous["codex_command"]


def round_one(bundle, arm="skill"):
    first = prepare("t", arm, compute="local", autonomy=True, model="m1")
    ws = first / "ws"
    (ws / "repo/README.md").write_text("edited in round one\n")
    (ws / "reproduce.sh").write_text("#!/bin/sh\n")
    (ws / "out/big").mkdir(parents=True)
    (ws / "out/big/volume.nii").write_text("data\n")
    (ws / "prompt.md").write_text("tampered\n")
    (ws / ".claude/skills/reproduce/SKILL.md").write_text("tampered\n")
    (first / "codex-home/sessions").mkdir(parents=True)
    (first / "codex-home/sessions/rollout-1.jsonl").write_text("{}\n")
    return first


def test_prior_run_carries_round_one_outputs_with_a_fresh_prompt_and_skills(bundle):
    first = round_one(bundle)
    second = prepare("t", "skill", compute="local", autonomy=True, model="m1", prior_run=first)
    ws = second / "ws"
    assert (ws / "repo/README.md").read_text() == "edited in round one\n"
    assert (ws / "reproduce.sh").is_file() and (ws / "out/big/volume.nii").is_file()
    launch, prior = (json.loads((r / "launch.json").read_text()) for r in (second, first))
    assert launch["prompt_sha256"] == prior["prompt_sha256"]
    assert hashlib.sha256((ws / "prompt.md").read_bytes()).hexdigest() == prior["prompt_sha256"]
    assert (ws / ".claude/skills/reproduce/SKILL.md").read_text() == (prepare_module.SKILLS / "claude/reproduce/SKILL.md").read_text()
    assert launch["prior_run"] == str(first)
    assert not any((second / "codex-home").rglob("rollout-*.jsonl"))


def test_prior_run_leaves_out_excluded_paths(bundle):
    first = round_one(bundle)
    ws = prepare("t", "skill", compute="local", autonomy=True, model="m1", prior_run=first,
                 prior_exclude=["out/big", "*.sh"]) / "ws"
    assert not (ws / "out/big").exists() and not (ws / "reproduce.sh").exists()
    assert (ws / "repo/README.md").read_text() == "edited in round one\n"


def test_prior_run_of_another_arm_or_model_is_refused(bundle):
    first = round_one(bundle)
    with pytest.raises(SystemExit, match="arm"):
        prepare("t", "plain", compute="local", autonomy=True, model="m1", prior_run=first)
    with pytest.raises(SystemExit, match="model"):
        prepare("t", "skill", compute="local", autonomy=True, model="m2", prior_run=first)


def test_prior_run_without_launch_record_is_refused(bundle, tmp_path):
    (tmp_path / "empty/ws").mkdir(parents=True)
    with pytest.raises(SystemExit, match="launch.json"):
        prepare("t", "skill", compute="local", prior_run=tmp_path / "empty")


def test_sessions_prepared_in_the_same_second_get_their_own_runs(bundle, monkeypatch):
    class FrozenClock(prepare_module.dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 11, 23, 10, 0, 0)
    monkeypatch.setattr(prepare_module.dt, "datetime", FrozenClock)
    runs = [prepare("t", "plain", compute="local") for _ in range(3)]
    assert [r.name for r in runs] == ["plain-2026-11-23-10-00-00", "plain-2026-11-23-10-00-00-2", "plain-2026-11-23-10-00-00-3"]
