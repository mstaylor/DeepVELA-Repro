"""evaluation.mask_source builds a condition's masked source archive and its masked.txt from a mask spec."""

import subprocess
import tarfile

import pytest

from evaluation.mask_source import MaskError, apply_masks, build_condition


def tree(tmp_path, files):
    root = tmp_path / "tree"
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


def test_a_replacement_must_match_exactly_as_often_as_the_spec_says(tmp_path):
    root = tree(tmp_path, {"README.md": "mean = 0.86170\nmean = 0.86170\n"})
    with pytest.raises(MaskError):
        apply_masks(root, [{"path": "README.md", "old": "mean = 0.86170", "new": "mean = <masked>", "count": 1,
                            "what": "reference value"}])


def test_a_replacement_that_matches_nothing_is_refused(tmp_path):
    root = tree(tmp_path, {"README.md": "nothing here\n"})
    with pytest.raises(MaskError):
        apply_masks(root, [{"path": "README.md", "old": "docker", "new": "", "what": "container prose"}])


def test_masks_delete_files_and_edit_text_and_record_each_change(tmp_path):
    root = tree(tmp_path, {"Dockerfile": "FROM x\n", "README.md": "intro\n## Setup\nuse docker\n## Run\nrun.py\n"})
    record = apply_masks(root, [
        {"path": "Dockerfile", "delete": True, "what": "container specification"},
        {"path": "README.md", "old": "## Setup\nuse docker\n", "new": "", "what": "setup prose"},
    ])
    assert not (root / "Dockerfile").exists()
    assert (root / "README.md").read_text() == "intro\n## Run\nrun.py\n"
    assert record == ["Dockerfile: deleted (container specification)", "README.md: edited (setup prose)"]


def git_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "bench").mkdir(parents=True)
    (repo / "bench/README.md").write_text("mean = 0.86170\nsetup with docker\n")
    (repo / "bench/Dockerfile").write_text("FROM x\n")
    (repo / "other.txt").write_text("not archived\n")
    for command in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c"]):
        subprocess.run(["git", "-C", str(repo), *command], check=True)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True,
                            text=True).stdout.strip()
    return repo, commit


def test_a_condition_archive_has_the_base_masks_and_its_own_and_is_byte_identical_on_rebuild(tmp_path):
    repo, commit = git_repo(tmp_path)
    spec = {"commit": commit, "paths": ["bench"],
            "base": [{"path": "bench/README.md", "old": "0.86170", "new": "<masked>", "what": "reference value"}],
            "conditions": {"c1": {"title": "Software masked", "masks": [
                {"path": "bench/Dockerfile", "delete": True, "what": "container specification"},
                {"path": "bench/README.md", "old": "setup with docker\n", "new": "", "what": "setup prose"}]}}}
    first = build_condition(spec, "c1", repo, tmp_path / "out1")
    second = build_condition(spec, "c1", repo, tmp_path / "out2")
    assert (first / "source.tar.gz").read_bytes() == (second / "source.tar.gz").read_bytes()
    with tarfile.open(first / "source.tar.gz") as archive:
        names = sorted(m.name for m in archive.getmembers() if m.isfile())
        readme = archive.extractfile("bench/README.md").read().decode()
    assert names == ["bench/README.md"]
    assert readme == "mean = <masked>\n"
    masked = (first / "masked.txt").read_text()
    assert commit in masked and "Software masked" in masked
    assert "bench/Dockerfile: deleted (container specification)" in masked
    assert "bench/README.md: edited (reference value)" in masked


def test_an_unknown_condition_is_refused(tmp_path):
    repo, commit = git_repo(tmp_path)
    with pytest.raises(MaskError):
        build_condition({"commit": commit, "paths": ["bench"], "base": [], "conditions": {}}, "c9", repo, tmp_path)
