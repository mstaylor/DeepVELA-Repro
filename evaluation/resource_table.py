"""Writes the token study's before and after artifacts table in the layout of the paper's Table II, from the sessions
table of evaluation.traces and the Codex transcripts:

    python -m evaluation.resource_table sessions.csv --runs-root <runs> --out-tex <table.tex> --out-csv <cells.csv> \
        --label <latex label>

Tool calls follow the paper's rule and leave out waits and read-only status checks on a running command. A wait is
the harness wait tool. A poll is a write_stdin call that sends no input to a running command. A status check is a
command made only of the programs in STATUS_PROGRAMS. Tokens are the main session total including cache reads, and
time is the session's wall-clock time. The caption names the GPU, harness version and model recorded by the runs.
"""

from __future__ import annotations

import argparse
import csv
import enum
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from evaluation.traces import CODEX_TRANSCRIPTS, read_jsonl

STATUS_PROGRAMS = frozenset({"sleep", "ps", "pgrep", "pstree", "squeue", "sacct", "tail", "nvidia-smi", "du", "df",
                             "wc", "true", "date", "uptime", "free"})
CONDITIONS = {"C0": "C0 Full reference", "C1": "C1 Software masked", "C2": "C2 Problem masked",
              "C3": "C3 Dataset masked", "C4": "C4 Metrics masked", "C5": "C5 Reference solution masked",
              "C6": "C6 Documentation masked", "All": r"\textbf{All conditions}"}
WORKFLOWS = {"plain": "Prompt-Only", "skill": "Skill-guided", "builder-skill": "Builder + Reproducer"}
ALL_CONDITIONS = "All"
FRESH_ROUND, PRIOR_ROUND = 1, 2
CAPTION = ("Mean agent resource use per MLPerf 3D U-Net session on TACC Vista before (Round~1, fresh workspace) and "
           "after (Round~2, staged Round~1 workspace) artifacts, by C0--C6 condition and workflow. Each session ran on "
           "one {gpu} node with Codex CLI \\texttt{{v{version}}} and {model} at the default reasoning effort, under a "
           "one-hour cap. Tool calls exclude waits and read-only status checks on a running command. Total tokens and "
           "wall-clock time are measured for the main session, with cached context reads included in total tokens. "
           "Means over three trials.")
TOOL_PATTERN = re.compile(r"tools\.(\w+)\(")
COMMAND_PATTERN = re.compile(r'cmd:\s*("(?:[^"\\]|\\.)*")')
SEPARATOR_PATTERN = re.compile(r"\|\||&&|;|\||\n")


class CallKind(enum.Enum):
    WORK = "work"
    WAIT = "wait"
    POLL = "poll"
    STATUS_CHECK = "status_check"


def commands(code: str) -> list[str]:
    return [json.loads(literal) for literal in COMMAND_PATTERN.findall(code)]


def only_status_programs(command_lines: list[str]) -> bool:
    programs = [segment.split()[0] for command in command_lines for segment in SEPARATOR_PATTERN.split(command)
                if segment.strip()]
    return bool(programs) and all(program in STATUS_PROGRAMS for program in programs)


def classify_codex_call(payload: dict) -> CallKind:
    if payload.get("name") == "wait":
        return CallKind.WAIT
    code = str(payload.get("input") or payload.get("arguments") or "")
    tools = TOOL_PATTERN.findall(code)
    if tools and set(tools) == {"write_stdin"} and not re.search(r'chars:\s*"[^"]', code):
        return CallKind.POLL
    if tools and set(tools) == {"exec_command"} and only_status_programs(commands(code)):
        return CallKind.STATUS_CHECK
    return CallKind.WORK


def counted_calls(path: Path) -> int:
    return sum(1 for record in read_jsonl(path)
               if record.get("type") == "response_item" and isinstance(record.get("payload"), dict)
               and str(record["payload"].get("type", "")).endswith("_call")
               and classify_codex_call(record["payload"]) is CallKind.WORK)


def rollout(run: Path) -> Path:
    folder, pattern = CODEX_TRANSCRIPTS
    paths = sorted((run / folder).rglob(pattern))
    if len(paths) != 1:
        raise ValueError(f"{run} has {len(paths)} Codex transcripts, expected one main session")
    return paths[0]


def load_sessions(sessions_csv: Path, runs_root: Path) -> list[dict]:
    with sessions_csv.open(newline="") as handle:
        return [{"condition": row["condition"], "arm": row["arm"], "round": int(row["round"]), "run": row["run"],
                 "calls": counted_calls(rollout(runs_root / row["run"])), "total": float(row["total"]),
                 "wall_seconds": float(row["wall_seconds"])}
                for row in csv.DictReader(handle) if row.get("usage_limited") != "True"]


def means(rows: list[dict]) -> dict[str, float]:
    return {"calls": statistics.fmean(row["calls"] for row in rows),
            "tokens": statistics.fmean(row["total"] for row in rows) / 1e6,
            "minutes": statistics.fmean(row["wall_seconds"] for row in rows) / 60}


def cells(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["condition"], row["arm"], row["round"])].append(row)
        groups[(ALL_CONDITIONS, row["arm"], row["round"])].append(row)
    conditions = [c for c in CONDITIONS if any(key[0] == c for key in groups)]
    arms = [a for a in WORKFLOWS if any(key[1] == a for key in groups)]
    table = []
    for condition in conditions:
        for arm in arms:
            fresh, prior = groups.get((condition, arm, FRESH_ROUND)), groups.get((condition, arm, PRIOR_ROUND))
            if not fresh or not prior:
                continue
            before, after = means(fresh), means(prior)
            table.append({"condition": condition, "arm": arm,
                          **{metric: (before[metric], after[metric]) for metric in before}})
    return table


def change(before: float, after: float) -> int:
    return round((after - before) / before * 100) if before else 0


def change_cell(before: float, after: float, bold: bool) -> str:
    percent = change(before, after)
    text = f"{percent:+d}\\%" if percent else "0\\%"
    text = f"\\textbf{{{text}}}" if bold else text
    if percent < 0:
        return f"\\textcolor{{reductiongreen}}{{{text}}}"
    if percent > 0:
        return f"\\textcolor{{increasered}}{{{text}}}"
    return text


def row_latex(cell: dict, first_in_condition: bool) -> str:
    bold = cell["condition"] == ALL_CONDITIONS
    label = CONDITIONS[cell["condition"]] if first_in_condition else ""
    calls, tokens, minutes = cell["calls"], cell["tokens"], cell["minutes"]
    return (f"{label} & {WORKFLOWS[cell['arm']]}\n"
            f"& {calls[0]:.1f} & {calls[1]:.1f} & {change_cell(*calls, bold)}\n"
            f"& {tokens[0]:.2f} & {tokens[1]:.2f} & {change_cell(*tokens, bold)}\n"
            f"& {minutes[0]:.1f} & {minutes[1]:.1f} & {change_cell(*minutes, bold)} \\\\")


def render_latex(table: list[dict], caption: str, label: str) -> str:
    lines = [r"\begin{table*}[!t]", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\begingroup",
             r"\footnotesize", r"\renewcommand{\arraystretch}{0.92}", r"\setlength{\tabcolsep}{3.5pt}",
             r"\definecolor{reductiongreen}{RGB}{33,137,33}", r"\definecolor{increasered}{RGB}{178,34,34}",
             r"\begin{tabular}{@{}ll rrr rrr rrr@{}}", r"\toprule",
             r"& & \multicolumn{3}{c}{\textbf{Tool calls}}",
             r"  & \multicolumn{3}{c}{\textbf{Tokens (M)}}",
             r"  & \multicolumn{3}{c}{\textbf{Time (min)}} \\",
             r"\cmidrule(lr){3-5}", r"\cmidrule(lr){6-8}", r"\cmidrule(l){9-11}",
             r"\textbf{Condition} & \textbf{Workflow}",
             r"& \textbf{Before} & \textbf{After} & $\Delta$ (\%)",
             r"& \textbf{Before} & \textbf{After} & $\Delta$ (\%)",
             r"& \textbf{Before} & \textbf{After} & $\Delta$ (\%) \\", r"\midrule"]
    previous = None
    for cell in table:
        if previous is not None and cell["condition"] != previous:
            lines.append(r"\midrule" if cell["condition"] == ALL_CONDITIONS else r"\addlinespace[1.5pt]")
        lines.append(row_latex(cell, cell["condition"] != previous))
        previous = cell["condition"]
    lines += [r"\bottomrule", r"\end{tabular}", r"\endgroup", r"\vspace{-6pt}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def single(values: set[str], name: str) -> str:
    if len(values) != 1:
        raise ValueError(f"runs record {len(values)} values for {name}: {sorted(values)}")
    return values.pop()


def environment(runs: list[Path]) -> dict[str, str]:
    gpus, models, versions = set(), set(), set()
    for run in runs:
        platform = (run / "session-platform.txt").read_text().splitlines()
        header = next(index for index, line in enumerate(platform) if line.startswith("name,"))
        gpus.add(platform[header + 1].split(",")[0])
        models.add(json.loads((run / "session.json").read_text())["model"])
        meta = json.loads(rollout(run).open("rb").readline().decode("utf-8", errors="replace"))
        versions.add(meta["payload"]["cli_version"])
    return {"gpu": single(gpus, "GPU").replace("NVIDIA ", "NVIDIA~"), "model": single(models, "model"),
            "version": single(versions, "Codex version")}


def model_name(model_id: str) -> str:
    return " ".join(part.upper() if part == "gpt" else part.capitalize() for part in model_id.split("-")) \
        .replace("GPT ", "GPT-")


def write_cells(path: Path, table: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "arm", "calls_before", "calls_after", "calls_change", "tokens_m_before",
                         "tokens_m_after", "tokens_change", "minutes_before", "minutes_after", "minutes_change"])
        for cell in table:
            writer.writerow([cell["condition"], cell["arm"],
                             *(value for metric in ("calls", "tokens", "minutes")
                               for value in (*cell[metric], change(*cell[metric])))])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sessions", type=Path)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--out-tex", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    rows = load_sessions(args.sessions, args.runs_root)
    env = environment([args.runs_root / row["run"] for row in rows])
    caption = CAPTION.format(gpu=env["gpu"], version=env["version"], model=model_name(env["model"]))
    table = cells(rows)
    args.out_tex.write_text(render_latex(table, caption, args.label))
    write_cells(args.out_csv, table)
    print(args.out_tex)
    print(args.out_csv)


if __name__ == "__main__":
    main()