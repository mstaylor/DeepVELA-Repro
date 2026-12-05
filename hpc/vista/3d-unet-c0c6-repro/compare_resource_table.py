"""Places the paper's A100 resource table beside the Vista table built by the VelaBench agent table script.

    python compare_resource_table.py --paper-tex ~/VelaBench/main.tex --vista-tex vista-table.tex \
        --tex-out results/c0c6-vista/resource-a100-vs-vista.tex --csv-out results/c0c6-vista/resource-a100-vs-vista.csv

The paper side keeps the printed values and changes. The Vista side takes the builder's means and turns its
reduction column into a signed change.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

METRICS = ("calls", "tokens_m", "minutes")
HEADERS = ("Tool calls", "Tokens (M)", "Time (min)")


def table_body(text: str, label: str | None) -> str:
    if label:
        start = text.index(f"\\label{{{label}}}")
        text = text[start:text.index("\\end{tabular}", start)]
    else:
        text = text[:text.index("\\end{tabular}")]
    first = text.index("\\midrule")
    return text[first:text.index("\\bottomrule", first)]


def clean(cell: str) -> str:
    cell = re.sub(r"\\(addlinespace(\[[^\]]*\])?|midrule)", "", cell)
    while (unwrapped := re.sub(r"\\(textbf|textcolor\{[a-z]+\})\{([^{}]*)\}", r"\2", cell)) != cell:
        cell = unwrapped
    return cell.replace("$-$", "-").replace("\\%", "").strip()


def rows(body: str, signed_change: bool) -> dict[tuple[str, str], list[float]]:
    out, condition = {}, None
    for raw in body.split("\\\\"):
        cells = [clean(c) for c in raw.split("&")]
        if len(cells) != 11:
            continue
        condition = cells[0] or condition
        values = [float(c) for c in cells[2:]]
        if not signed_change:
            values[2::3] = [-v for v in values[2::3]]
        out[(condition, cells[1])] = values
    return out


def change(value: float, bold: bool) -> str:
    text = f"{value:+.0f}\\%" if round(value) else "0\\%"
    text = f"\\textbf{{{text}}}" if bold else text
    if round(value) == 0:
        return text
    return f"\\textcolor{{{'reductiongreen' if value < 0 else 'increasered'}}}{{{text}}}"


def block(values: list[float], bold: bool) -> str:
    parts = []
    for i, digits in zip(range(0, 9, 3), (1, 2, 1)):
        parts += [f"{values[i]:.{digits}f}", f"{values[i + 1]:.{digits}f}", change(values[i + 2], bold)]
    return " & ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paper-tex", type=Path, required=True)
    parser.add_argument("--paper-label", default="tab:mlperf-c0-c6-agent-before-after-artifacts")
    parser.add_argument("--vista-tex", type=Path, required=True)
    parser.add_argument("--paper-name", default="NVIDIA A100 (DeepVELA Table V)")
    parser.add_argument("--vista-name", default="Vista GH200 (this reproduction)")
    parser.add_argument("--tex-out", type=Path, required=True)
    parser.add_argument("--csv-out", type=Path, required=True)
    args = parser.parse_args()

    paper = rows(table_body(args.paper_tex.read_text(), args.paper_label), signed_change=True)
    vista = rows(table_body(args.vista_tex.read_text(), None), signed_change=False)
    assert list(paper) == list(vista), (list(paper), list(vista))
    assert len(paper) == 24

    lines = [r"\begin{table*}[!t]", r"\centering",
             r"\caption{Mean agent resource use per MLPerf 3D U-Net session before (Round~1, fresh workspace) and "
             r"after (Round~2, staged Round~1 workspace) artifacts, on NVIDIA A100 as published and on Vista GH200 "
             r"in this reproduction, by C0--C6 condition and workflow. Tool calls exclude waits and read-only status "
             r"checks on a running command. Total tokens and wall-clock time are measured for the main session, "
             r"with cached context reads included in total tokens. Means over three trials.}",
             r"\label{tab:mlperf-c0-c6-agent-before-after-artifacts-a100-vs-vista}",
             r"\begingroup", r"\footnotesize", r"\renewcommand{\arraystretch}{0.92}", r"\setlength{\tabcolsep}{2.5pt}",
             r"\definecolor{reductiongreen}{RGB}{33,137,33}", r"\definecolor{increasered}{RGB}{178,34,34}",
             r"\begin{tabular}{@{}ll rrr rrr rrr @{\hspace{8pt}} rrr rrr rrr@{}}", r"\toprule",
             rf"& & \multicolumn{{9}}{{c}}{{\textbf{{{args.paper_name}}}}} & \multicolumn{{9}}{{c}}{{\textbf{{{args.vista_name}}}}} \\",
             r"\cmidrule(lr){3-11}\cmidrule(l){12-20}",
             "& & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{\textbf{{{h}}}}}" for h in HEADERS * 2) + r" \\",
             "".join(rf"\cmidrule(lr){{{c}-{c + 2}}}" for c in range(3, 21, 3)),
             r"\textbf{Condition} & \textbf{Workflow} & "
             + " & ".join([r"\textbf{Before} & \textbf{After} & $\Delta$ (\%)"] * 6) + r" \\", r"\midrule"]
    previous = None
    csv_rows = []
    for (condition, workflow), a100 in paper.items():
        summary = condition == "All conditions"
        if previous and condition != previous:
            lines.append(r"\midrule" if summary else r"\addlinespace[1.5pt]")
        label = "" if condition == previous else (rf"\textbf{{{condition}}}" if summary else condition)
        lines.append(f"{label} & {workflow} & {block(a100, summary)} & {block(vista[(condition, workflow)], summary)} \\\\")
        previous = condition
        for platform, values in (("A100 paper", a100), ("Vista GH200", vista[(condition, workflow)])):
            record = {"platform": platform, "condition": condition, "workflow": workflow}
            for i, metric in enumerate(METRICS):
                record |= {f"{metric}_before": values[3 * i], f"{metric}_after": values[3 * i + 1],
                           f"{metric}_change_pct": values[3 * i + 2]}
            csv_rows.append(record)
    lines += [r"\bottomrule", r"\end{tabular}", r"\endgroup", r"\end{table*}", ""]

    args.tex_out.parent.mkdir(parents=True, exist_ok=True)
    args.tex_out.write_text("\n".join(lines))
    with args.csv_out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(args.tex_out, args.csv_out)


if __name__ == "__main__":
    main()
