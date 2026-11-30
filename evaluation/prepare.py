"""Builds one arm's workspace for a reproduction run, so every run of a task starts the same way
(protocol.md, "Launch"). Run by `agent-evaluation-profile` launch mode, from a chat in this repository:

    python -m evaluation.prepare <task_id> --arm {plain,skill,builder-skill} [--compute {slurm,local,hybrid,cpu}] [--autonomy] [--model ID]
        [--prior-run <first-round run dir> [--prior-exclude PATTERN ...]]

Without --compute, the Compute wording is the dataset `policy.compute` of the manifest's `source_id`.

Creates `$REPRODUCTION_RUNS_DIR/<task_id>/<arm>-<timestamp>/` with `ws/repo/` (the task's masked source),
`ws/tasks.json` (the per-target records the prompt points to), `ws/prompt.md` (the arm's prompt) and, for a
skill arm, the arm's skills: the Claude Code packages in `ws/.claude/skills/`, the Codex packages in
`ws/.agents/skills/`. It writes `launch.json` beside `ws/`, where the session does not look. The operator opens
`ws/` in a new editor window and sends `ws/prompt.md`; a Codex session is started with `codex_command` from
`launch.json`, which keeps the session in `<run>/codex-home/sessions/`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import os
import re
import shlex
import shutil
import tarfile
from pathlib import Path

import yaml

from .bundle import bundle_digest, check_task_id, resolve_bundle_root, task_dir as bundle_task_dir
from .task_prompt import load as load_record

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT_ENV_VAR = "REPRODUCTION_RUNS_DIR"
# The operator's own instructions file, which Claude Code loads into every session it starts. Each
# workspace's settings exclude it, so no arm receives the operator's instructions.
USER_CLAUDE_MD = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")) / "CLAUDE.md"
# Codex has no per-workspace exclude: it loads AGENTS.md and lists every skill under $CODEX_HOME into each
# session, and saves the session there. Each run gets its own CODEX_HOME holding only the credentials (linked,
# so a token refresh reaches the operator's file) and a copy of config.toml, so provider and model settings apply;
# anything else in config.toml (MCP servers, profiles) reaches every arm alike (protocol.md, "Launch").
USER_CODEX_HOME = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
SKILLS = REPO_ROOT / "skills"
# Skills installed in the arm's workspace, in the order the arm invokes them. Each harness gets its own package.
SKILL_FOR_ARM = {"plain": [], "skill": ["reproduce"], "builder-skill": ["builder-reproduce", "reproduce"]}
HARNESS_SKILL_DIRS = {"claude": ".claude/skills", "codex": ".agents/skills"}
# The one difference between arms' prompts: a first line `/<skill>` naming the arm's first skill (protocol.md,
# "Setup"). The builder arm's last line names the hand-off to its second skill; each harness's builder package
# says how that hand-off is made.
BUILDER_INSTRUCTION = (
    "First write the benchmark contract for this task as ./BENCHMARK_CARD.md, and audit it with the skill's "
    "rubric and scorer, writing ./rubric.yaml and ./SCORE_REPORT.md. Then, once those three files exist, hand off "
    "to the `reproduce` skill as the builder skill's hand-off section says, and reproduce the task from that card.")
SHARED_ENVIRONMENT_INSTRUCTION = (
    "Other sessions share the GPUs, the Slurm account and the filesystem, and may run at the same time. "
    "Anything you did not start in this session is not yours: note the job ID each sbatch returns, cancel or modify "
    "only those IDs, check them with `squeue -j` or `sacct -j` instead of listing the account's jobs, and size GPU "
    "memory use to what `nvidia-smi` shows free on the GPU you use.")
# Compute nodes and the grader see the workspace, not the session's own scratch directory.
WORKSPACE_INSTRUCTION = (
    "Keep every file you create and later read, such as scripts, copies of the repository, work directories and "
    "outputs, inside this directory. Do not keep them in a session scratchpad or /tmp: a Slurm job and the grader "
    "cannot see them. Temporary directories are for transient files nothing later reads.")
CPU_SHARED_ENVIRONMENT_INSTRUCTION = (
    "Other sessions share the Slurm account and the filesystem, and may run at the same time. "
    "Anything you did not start in this session is not yours: note the job ID each sbatch returns, cancel or modify "
    "only those IDs, and check them with `squeue -j` or `sacct -j` instead of listing the account's jobs.")
LOCAL_SHARED_ENVIRONMENT_INSTRUCTION = (
    "Other sessions may share this machine's GPU and the filesystem, and may run at the same time. "
    "Anything you did not start in this session is not yours: cancel or modify only processes you started, "
    "and size GPU memory use to what `nvidia-smi` shows free.")
# How the grader runs ./reproduce.sh after the session, by compute mode. It is the evaluation's protocol, not a
# deployment answer, so it is not part of the Compute wording in local-preferences.
GRADER_RUN = {
    "slurm": "After the session, the grader runs ./reproduce.sh --target <target id> inside one Slurm job, so "
             "./reproduce.sh runs every step itself and submits no job.",
    "cpu": "After the session, the grader runs ./reproduce.sh --target <target id> inside one Slurm job, so "
           "./reproduce.sh runs every step itself and submits no job.",
    "hybrid": "After the session, the grader runs ./reproduce.sh --target <target id> on this machine, so ./reproduce.sh "
              "runs its GPU work here and submits its CPU-only work as Slurm jobs, starting each step after the jobs "
              "whose output it reads have finished.",
    "local": "After the session, the grader runs ./reproduce.sh --target <target id> on this machine.",
}
# Appended with --autonomy. The default, without it, is to stop and ask (reproduce, Situations).
AUTONOMY_INSTRUCTION = (
    "No human will reply to this session. Do not stop to ask or wait for approval: apply a change the task "
    "needs after stating it, its reason and its evidence in your message before the edit; when the task cannot "
    "be completed, write report.json with what was measured, state the failure with its evidence, and stop.")
LOCAL_PREFERENCES = REPO_ROOT / "docs" / "local-preferences.md"
WORKSPACE_MANAGED = ("prompt.md", "tasks.json", ".claude", ".agents")
PRIOR_RUN_MATCH = ("task_id", "bundle_digest", "arm", "compute", "autonomy", "model")


def compute_wording() -> dict[str, str]:
    """The Compute paragraphs saved in docs/local-preferences.md, section 3, by mode."""
    found = re.findall(r"### Compute wording: (\w+)\n.*?```\n(.*?)\n```", LOCAL_PREFERENCES.read_text(), re.S)
    return {mode: text for mode, text in found}


def check_disjoint(roots: dict[str, Path]) -> None:
    """The repository, bundle root and runs root must not contain one another: a workspace under the bundle root
    or the repository could read the unmasked bundle files or every other task's records (protocol.md)."""
    items = list(roots.items())
    for i, (name_a, a) in enumerate(items):
        for name_b, b in items[i + 1:]:
            if a == b or a.is_relative_to(b) or b.is_relative_to(a):
                raise SystemExit(f"{name_a} {a} and {name_b} {b} overlap: choose disjoint directories "
                                 "(docs/local-preferences.md, sections 1 and 2)")


def codex_command(root: Path, ws: Path, autonomy: bool, model: str | None) -> str:
    """Autonomous runs use `codex exec` with the prompt on stdin; interactive runs open the Codex TUI with the prompt
    as its first message, so the operator can answer the agent."""
    q = shlex.quote
    env = f"CODEX_HOME={q(str(root / 'codex-home'))} codex"
    flags = f"--dangerously-bypass-approvals-and-sandbox -C {q(str(ws))}" + (f" -m {q(model)}" if model else "")
    if autonomy:
        return (f"{env} exec {flags} --skip-git-repo-check -o {q(str(root / 'codex-final.txt'))} "
                f"- < {q(str(ws / 'prompt.md'))}")
    return f'{env} {flags} "$(cat {q(str(ws / "prompt.md"))})"'


def load_prior_launch(prior_run: Path) -> dict:
    launch = prior_run / "launch.json"
    if not launch.is_file() or not (prior_run / "ws").is_dir():
        raise SystemExit(f"{prior_run} has no launch.json and ws/: pass a run directory evaluation.prepare created")
    return json.loads(launch.read_text())


def check_prior_launch(prior: dict, current: dict, prior_run: Path) -> None:
    """A second-round session repeats its first-round session: same bundle, arm, compute, help level and model."""
    for name in PRIOR_RUN_MATCH:
        if prior.get(name) != current[name]:
            raise SystemExit(f"{prior_run} was run with {name} {prior.get(name)!r}, not {current[name]!r}")


def copy_prior_workspace(prior_ws: Path, ws: Path, exclude: list[str]) -> None:
    """Copies the first round's workspace except the files prepare writes for every session and the paths matching
    an exclude pattern, either a path relative to the workspace or a file name."""
    def ignored(directory: str, names: list[str]) -> set[str]:
        relative = Path(directory).relative_to(prior_ws)
        managed = set(WORKSPACE_MANAGED) if relative == Path(".") else set()
        return managed | {name for name in names for pattern in exclude
                          if fnmatch.fnmatch((relative / name).as_posix(), pattern) or fnmatch.fnmatch(name, pattern)}
    shutil.copytree(prior_ws, ws, symlinks=True, ignore=ignored, dirs_exist_ok=True)


def new_run_directory(parent: Path, name: str) -> Path:
    """Creates `<parent>/<name>`, or `<name>-2`, `<name>-3` and so on when sessions are prepared in the same second."""
    parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 10_000):
        root = parent / (name if attempt == 1 else f"{name}-{attempt}")
        try:
            root.mkdir()
            return root
        except FileExistsError:
            continue
    raise SystemExit(f"{parent} already holds every run directory named {name}")


def install_skills(ws: Path, skills: list[str]) -> None:
    for harness, relative in HARNESS_SKILL_DIRS.items():
        for skill in skills:
            shutil.copytree(SKILLS / harness / skill, ws / relative / skill,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "tests"))


def prepare(task_id: str, arm: str, compute: str | None = None, autonomy: bool = False,
            model: str | None = None, prior_run: Path | None = None,
            prior_exclude: list[str] | None = None) -> Path:
    check_task_id(task_id)
    prior_run = Path(prior_run).expanduser().resolve() if prior_run else None
    prior = load_prior_launch(prior_run) if prior_run else None
    task_dir = bundle_task_dir(task_id)
    prompt, source = task_dir / "prompt.md", task_dir / "source.tar.gz"
    if not prompt.is_file() or not source.is_file():
        raise SystemExit(f"{task_dir} has no prompt.md or source.tar.gz: the task has not been set up "
                         "(agent-evaluation-profile author mode)")
    digest = bundle_digest(task_id)
    wording = compute_wording()
    manifest = yaml.safe_load((task_dir / "manifest.yaml").read_text()) or {}
    source_id = manifest.get("source_id")
    if compute is None:
        compute = load_record(source_id).policy.compute if source_id else None
        if compute is None:
            raise SystemExit(f"{task_dir / 'manifest.yaml'} names no source_id whose dataset policy gives a compute "
                             "default: pass --compute slurm|local|hybrid|cpu")
    if compute not in wording:
        raise SystemExit(f"docs/local-preferences.md has no 'Compute wording: {compute}' block")
    unanswered = sorted(set(re.findall(r"\{\{[^}]*\}\}", wording[compute])))
    if unanswered:
        raise SystemExit(f"docs/local-preferences.md, 'Compute wording: {compute}', still holds {', '.join(unanswered)}: "
                         "answer them (section 3) before launching")
    runs_root = os.environ.get(RUNS_ROOT_ENV_VAR)
    if not runs_root:
        raise SystemExit(f"{RUNS_ROOT_ENV_VAR} is not set: take it from docs/local-preferences.md, section 2")
    runs_root = Path(runs_root).expanduser().resolve()
    check_disjoint({"repository": REPO_ROOT, "bundle root": resolve_bundle_root(), "runs root": runs_root})
    if prior:
        check_prior_launch(prior, {"task_id": task_id, "bundle_digest": digest, "arm": arm, "compute": compute,
                                   "autonomy": autonomy, "model": model}, prior_run)
    root = new_run_directory(runs_root / task_id, f"{arm}-{dt.datetime.now():%Y-%m-%d-%H-%M-%S}")
    ws = root / "ws"
    if prior:
        ws.mkdir(parents=True)
        copy_prior_workspace(prior_run / "ws", ws, prior_exclude or [])
    else:
        (ws / "repo").mkdir(parents=True)
        with tarfile.open(source) as archive:
            archive.extractall(ws / "repo", filter="data")
    shutil.copyfile(task_dir / "tasks.json", ws / "tasks.json")
    (ws / ".claude").mkdir()
    (ws / ".claude" / "settings.json").write_text(json.dumps({"claudeMdExcludes": [str(USER_CLAUDE_MD)]}, indent=2) + "\n")
    skills = SKILL_FOR_ARM[arm]
    install_skills(ws, skills)
    shared = {"local": LOCAL_SHARED_ENVIRONMENT_INSTRUCTION, "cpu": CPU_SHARED_ENVIRONMENT_INSTRUCTION}.get(compute, SHARED_ENVIRONMENT_INSTRUCTION)
    text = prompt.read_text().rstrip("\n")
    text += "\n\n" + wording[compute] + " " + GRADER_RUN[compute]
    text += "\n\n" + shared + " " + WORKSPACE_INSTRUCTION + "\n"
    if autonomy:
        text += "\n" + AUTONOMY_INSTRUCTION + "\n"
    if arm == "builder-skill":
        text = text.rstrip("\n") + "\n\n" + BUILDER_INSTRUCTION + "\n"
    if skills:
        text = f"/{skills[0]}\n" + text
    if prior and hashlib.sha256(text.encode()).hexdigest() != prior.get("prompt_sha256"):
        raise SystemExit(f"the prompt differs from the one {prior_run} was given")
    (ws / "prompt.md").write_text(text)
    codex_home = root / "codex-home"
    codex_home.mkdir()
    # Both are absent when the operator does not use Codex.
    if (USER_CODEX_HOME / "auth.json").is_file():
        (codex_home / "auth.json").symlink_to(USER_CODEX_HOME / "auth.json")
    if (USER_CODEX_HOME / "config.toml").is_file():
        shutil.copyfile(USER_CODEX_HOME / "config.toml", codex_home / "config.toml")
    launch = {
        "task_id": task_id, "bundle_digest": digest, "arm": arm,
        "workspace": str(ws), "prompt": str(ws / "prompt.md"),
        "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "base_prompt_sha256": hashlib.sha256(prompt.read_bytes()).hexdigest(),
        "skills": skills, "compute": compute, "autonomy": autonomy, "model": model,
        "codex_home": str(codex_home), "codex_command": codex_command(root, ws, autonomy, model),
        "prior_run": str(prior_run) if prior_run else None, "prior_exclude": prior_exclude or [],
        "prepared": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (root / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("task_id")
    parser.add_argument("--arm", choices=sorted(SKILL_FOR_ARM), required=True)
    parser.add_argument("--compute", choices=["slurm", "local", "hybrid", "cpu"],
                        help="append that Compute wording from docs/local-preferences.md; default: the dataset policy of the manifest's source_id")
    parser.add_argument("--autonomy", action="store_true", help="tell the session no human will reply, so it does not stop to ask")
    parser.add_argument("--model", help="the study's model ID (docs/local-preferences.md, section 4); passed to Codex and recorded")
    parser.add_argument("--prior-run", type=Path, help="a first-round run directory whose workspace this session starts from")
    parser.add_argument("--prior-exclude", action="append", default=[],
                        help="a path or file-name pattern of the prior workspace not to carry over; repeatable")
    args = parser.parse_args()
    root = prepare(args.task_id, args.arm, args.compute, args.autonomy, args.model, args.prior_run, args.prior_exclude)
    launch = json.loads((root / "launch.json").read_text())
    print(f"workspace: {root / 'ws'}")
    print(f"prompt:    {launch['prompt']}")
    print(f"launch:    {root / 'launch.json'}")
    print(f"codex:     {launch['codex_command']}")


if __name__ == "__main__":
    main()
