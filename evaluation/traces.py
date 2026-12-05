"""Extracts agent calls and tokens from each session's transcripts into one CSV row per session, for the token study
(docs/vista-3d-unet-token-study-plan.md, Phase 4):

    python -m evaluation.traces --runs-root <runs root> --out sessions.csv <manifest.jsonl> [<manifest.jsonl> ...]

Each manifest line names one session: {"run": <run dir relative to the runs root>, "condition", "arm", "trial",
"round", "job_id"}. A run's transcripts are found by harness: Codex rollouts under `<run>/codex-home/sessions/`, and
Claude Code transcripts, including subagent transcripts, under `<run>/claude-home/projects/`. Tokens are summed over
the main session and its subagents, as in the paper's Table XVIII. `<run>/session.json`, written by the session job,
gives wall time and exit status, `<run>/agent.log` and `<run>/codex-exec.log` (where the experiments repository's
launcher writes Codex output) show whether the plan's usage limit cut the session short, and `<run>/ws/report.json`
gives the measured results.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterable

CODEX_TRANSCRIPTS = ("codex-home/sessions", "rollout-*.jsonl")
CLAUDE_TRANSCRIPTS = ("claude-home/projects", "*.jsonl")
EXIT_CODE_PATTERNS = (
    re.compile(r'\\*"exit_code\\*"\s*:\s*(-?\d+)'),
    re.compile(r"Process exited with code (-?\d+)"),
    re.compile(r"Exit code: (-?\d+)"),
)
FAILED_SCRIPT_PATTERN = re.compile(r"^Script (failed|error)", re.M)
USAGE_LIMIT_PATTERN = re.compile(r"hit your usage limit|usage limit reached", re.I)
HARNESS_LOGS = ("agent.log", "codex-exec.log")
MANIFEST_FIELDS = ("run", "condition", "arm", "trial", "round", "job_id")


class TraceError(ValueError):
    """A transcript or manifest cannot be read as the study expects."""


@dataclass
class SessionUsage:
    tool_calls: int = 0
    failed_calls: int = 0
    input_uncached: int = 0
    cache_write: int = 0
    cache_read: int = 0
    output: int = 0

    @property
    def total(self) -> int:
        return self.input_uncached + self.cache_write + self.cache_read + self.output

    def __add__(self, other: SessionUsage) -> SessionUsage:
        return SessionUsage(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(self)))


def read_jsonl(path: Path) -> list[dict]:
    records = []
    for number, raw in enumerate(path.read_bytes().split(b"\n"), 1):
        line = raw.decode("utf-8", errors="replace")
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise TraceError(f"{path}:{number} is not JSON: {error}") from error
    return records


def output_text(output) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        return "\n".join(item.get("text", "") if isinstance(item, dict) else str(item) for item in output)
    if isinstance(output, dict):
        return json.dumps(output)
    return ""


def codex_call_failed(output) -> bool:
    text = output_text(output)
    codes = [int(code) for pattern in EXIT_CODE_PATTERNS for code in pattern.findall(text)]
    return any(code != 0 for code in codes) or bool(FAILED_SCRIPT_PATTERN.search(text))


def codex_usage(path: Path) -> SessionUsage:
    """One Codex rollout. Its last token_count event holds the cumulative total; cached and cache-write input are
    parts of input_tokens, so uncached input is what remains."""
    usage, totals = SessionUsage(), None
    for record in read_jsonl(path):
        payload = record.get("payload") or {}
        kind = payload.get("type") if isinstance(payload, dict) else None
        if record.get("type") == "response_item" and kind:
            if kind.endswith("_call"):
                usage.tool_calls += 1
            elif kind.endswith("_call_output") and codex_call_failed(payload.get("output")):
                usage.failed_calls += 1
        elif record.get("type") == "event_msg" and kind == "token_count" and payload.get("info"):
            totals = payload["info"].get("total_token_usage") or totals
    if totals:
        cached = totals.get("cached_input_tokens", 0) or 0
        written = totals.get("cache_write_input_tokens", 0) or 0
        usage.input_uncached = (totals.get("input_tokens", 0) or 0) - cached - written
        usage.cache_read, usage.cache_write = cached, written
        usage.output = totals.get("output_tokens", 0) or 0
        if usage.input_uncached < 0:
            raise TraceError(f"{path}: cached and cache-write input exceed input_tokens")
    return usage


def claude_usage(path: Path) -> SessionUsage:
    """One Claude Code transcript. A message spans several lines that repeat its usage, so each message ID counts
    once, from its last line; tool calls and results count once per tool-use ID."""
    usage_by_message: dict[str, dict] = {}
    tool_uses: set[str] = set()
    failed: set[str] = set()
    for record in read_jsonl(path):
        message = record.get("message")
        if not isinstance(message, dict):
            continue
        content = message.get("content") if isinstance(message.get("content"), list) else []
        if record.get("type") == "assistant":
            if message.get("id") and message.get("usage"):
                usage_by_message[message["id"]] = message["usage"]
            tool_uses.update(item["id"] for item in content if item.get("type") == "tool_use")
        elif record.get("type") == "user":
            failed.update(item["tool_use_id"] for item in content
                          if item.get("type") == "tool_result" and item.get("is_error"))
    usage = SessionUsage(tool_calls=len(tool_uses), failed_calls=len(failed))
    for counts in usage_by_message.values():
        usage.input_uncached += counts.get("input_tokens", 0) or 0
        usage.cache_write += counts.get("cache_creation_input_tokens", 0) or 0
        usage.cache_read += counts.get("cache_read_input_tokens", 0) or 0
        usage.output += counts.get("output_tokens", 0) or 0
    return usage


def transcripts(run: Path) -> tuple[str, list[Path]]:
    found = {}
    for harness, (relative, pattern) in {"codex": CODEX_TRANSCRIPTS, "claude": CLAUDE_TRANSCRIPTS}.items():
        paths = sorted((run / relative).rglob(pattern)) if (run / relative).is_dir() else []
        if paths:
            found[harness] = paths
    if len(found) > 1:
        raise TraceError(f"{run} holds both Codex and Claude Code transcripts")
    return next(iter(found.items()), ("none", []))


def session_usage(run: Path) -> tuple[str, SessionUsage]:
    harness, paths = transcripts(run)
    reader = {"codex": codex_usage, "claude": claude_usage}.get(harness)
    return harness, sum((reader(path) for path in paths), SessionUsage()) if reader else SessionUsage()


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def reported_results(report: dict) -> dict[str, object]:
    return {f"{target}:{name}": value for target, results in report.items() if isinstance(results, dict)
            for name, value in results.items()}


def harness_log(run: Path) -> str:
    """The text of every harness log the run has, in HARNESS_LOGS order."""
    return "".join((run / name).read_text(errors="replace") for name in HARNESS_LOGS if (run / name).is_file())


def usage_limited(run: Path) -> bool:
    """The harness log shows the plan's usage limit, which ends a session before its task does."""
    return bool(USAGE_LIMIT_PATTERN.search(harness_log(run)))


def session_row(entry: dict, runs_root: Path) -> dict[str, object]:
    missing = [name for name in MANIFEST_FIELDS if name not in entry]
    if missing:
        raise TraceError(f"manifest entry {entry} lacks {', '.join(missing)}")
    run = runs_root / entry["run"]
    harness, usage = session_usage(run)
    session = read_json(run / "session.json")
    report_path = run / "ws" / "report.json"
    row = {name: entry[name] for name in MANIFEST_FIELDS}
    row |= {"harness": harness, "transcripts": len(transcripts(run)[1])}
    row |= asdict(usage) | {"total": usage.total}
    row |= {"wall_seconds": session.get("wall_seconds"), "exit_code": session.get("exit_code"),
            "timed_out": session.get("timed_out"), "usage_limited": usage_limited(run),
            "report": report_path.is_file()}
    return row | reported_results(read_json(report_path))


def load_manifests(paths: Iterable[Path]) -> list[dict]:
    return [entry for path in paths for entry in read_jsonl(path)]


def write_sessions(manifests: Iterable[Path], runs_root: Path, out: Path) -> list[dict[str, object]]:
    rows = [session_row(entry, runs_root) for entry in load_manifests(manifests)]
    columns = list(dict.fromkeys(name for row in rows for name in row))
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--runs-root", type=Path, required=True, help="the directory the manifests' run paths are relative to")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = write_sessions(args.manifests, args.runs_root.expanduser().resolve(), args.out)
    print(f"{len(rows)} sessions -> {args.out}")


if __name__ == "__main__":
    main()
