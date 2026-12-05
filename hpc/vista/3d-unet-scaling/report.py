"""Summarizes the 3D U-Net data-parallel scaling executions and draws their charts.

    python report.py --executions executions.tsv --runs-root SCALING_ROOT --out-dir results --charts-dir charts

Warm-up and invalid executions are excluded. Each (mode, nodes) reports the mean and sample standard deviation of
wall, rank, merge and evaluation seconds over its measured executions. Strong speedup is T(1)/T(N) and efficiency
speedup/N, weak efficiency T(1)/T(N), both on mean wall time. Imbalance is the slowest rank over the mean rank.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

PHASES = ("wall_s", "ranks_s", "merge_s", "evaluation_s")


def read_executions(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def spread(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0}


def summarize(rows: list[dict]) -> dict:
    groups: dict[tuple[str, int], list[dict]] = {}
    for r in rows:
        if r["warmup"] == "0" and r["valid"] == "1":
            groups.setdefault((r["mode"], int(r["nodes"])), []).append(r)
    summary = {key: {"measured": len(members), **{p: spread([float(m[p]) for m in members]) for p in PHASES}}
               for key, members in groups.items()}
    for (mode, nodes), entry in summary.items():
        base = summary.get((mode, 1))
        if base is None:
            continue
        ratio = base["wall_s"]["mean"] / entry["wall_s"]["mean"]
        if mode == "strong":
            entry["speedup"], entry["efficiency"] = ratio, ratio / nodes
        else:
            entry["efficiency"] = ratio
    return dict(sorted(summary.items()))


def rank_imbalance(runs_root: Path, mode: str, nodes: int, job: str, execution: int) -> float:
    exec_dir = runs_root / mode / f"N{nodes}" / f"job{job}-exec{execution}"
    seconds = [json.loads(p.read_text())["seconds"] for p in sorted(exec_dir.glob("plain-rank*/rank_time.json"))]
    return max(seconds) / statistics.mean(seconds)


def write_summary(summary: dict, rows: list[dict], runs_root: Path, out: Path) -> None:
    imbalance: dict[tuple[str, int], list[float]] = {}
    for r in rows:
        if r["warmup"] == "0" and r["valid"] == "1":
            imbalance.setdefault((r["mode"], int(r["nodes"])), []).append(
                rank_imbalance(runs_root, r["mode"], int(r["nodes"]), r["job"], int(r["execution"])))
    fields = ["mode", "nodes", "measured"] + [f"{p}_{s}" for p in PHASES for s in ("mean", "std")] + [
        "speedup", "efficiency", "imbalance_mean"]
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for (mode, nodes), entry in summary.items():
            writer.writerow({"mode": mode, "nodes": nodes, "measured": entry["measured"],
                             **{f"{p}_{s}": round(entry[p][s], 3) for p in PHASES for s in ("mean", "std")},
                             "speedup": round(entry["speedup"], 3) if "speedup" in entry else "",
                             "efficiency": round(entry["efficiency"], 3) if "efficiency" in entry else "",
                             "imbalance_mean": round(statistics.mean(imbalance[(mode, nodes)]), 3)})


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)


def legend_below(ax) -> None:
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=True)


def draw(summary: dict, charts_dir: Path, chart_format: str) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    charts_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for mode in ("strong", "weak"):
        points = [(n, e) for (m, n), e in summary.items() if m == mode]
        if not points:
            continue
        nodes = [n for n, _ in points]
        fig, ax = plt.subplots(figsize=(6, 4.2), facecolor="white")
        ax.errorbar(nodes, [e["wall_s"]["mean"] for _, e in points], yerr=[e["wall_s"]["std"] for _, e in points],
                    marker="o", capsize=5, color="#1f4e79", label="End to end")
        ax.errorbar(nodes, [e["ranks_s"]["mean"] for _, e in points], yerr=[e["ranks_s"]["std"] for _, e in points],
                    marker="s", capsize=5, color="#c55a11", label="Rank inference")
        ax.set_xscale("log", base=2)
        ax.set_xticks(nodes, [str(n) for n in nodes])
        ax.minorticks_off()
        style(ax, f"3D U-Net KiTS19 {mode} scaling on Vista GH200", "Nodes", "Seconds")
        legend_below(ax)
        fig.subplots_adjust(bottom=0.28)
        path = charts_dir / f"{mode}-scaling-time.{chart_format}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

        fig, ax = plt.subplots(figsize=(6, 4.2), facecolor="white")
        positions = range(len(nodes))
        bottom = [0.0] * len(nodes)
        for phase, label, color in (("ranks_s", "Rank inference", "#c55a11"), ("merge_s", "Log merge", "#7f7f7f"),
                                    ("evaluation_s", "Evaluation", "#1f4e79")):
            heights = [e[phase]["mean"] for _, e in points]
            ax.bar(positions, heights, bottom=bottom, color=color, edgecolor="black", linewidth=0.8, label=label)
            bottom = [b + h for b, h in zip(bottom, heights)]
        ax.set_xticks(list(positions), [str(n) for n in nodes])
        style(ax, f"3D U-Net KiTS19 {mode} scaling phases", "Nodes", "Mean seconds")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=True)
        fig.subplots_adjust(bottom=0.28)
        path = charts_dir / f"{mode}-scaling-phases.{chart_format}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    strong = [(n, e) for (m, n), e in summary.items() if m == "strong" and "speedup" in e]
    if strong:
        fig, ax = plt.subplots(figsize=(6, 4.2), facecolor="white")
        nodes = [n for n, _ in strong]
        ax.plot(nodes, [e["speedup"] for _, e in strong], marker="o", color="#1f4e79", label="Speedup S(N)")
        ax.plot(nodes, [e["efficiency"] for _, e in strong], marker="s", color="#c55a11", label="Efficiency S(N)/N")
        ax.set_xscale("log", base=2)
        ax.set_xticks(nodes, [str(n) for n in nodes])
        ax.minorticks_off()
        style(ax, "3D U-Net KiTS19 strong scaling speedup on Vista GH200", "Nodes", "Ratio")
        legend_below(ax)
        fig.subplots_adjust(bottom=0.28)
        path = charts_dir / f"strong-scaling-speedup.{chart_format}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--executions", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--charts-dir", type=Path, required=True)
    parser.add_argument("--chart-format", default="png")
    args = parser.parse_args()
    rows = read_executions(args.executions)
    summary = summarize(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_summary(summary, rows, args.runs_root, args.out_dir / "scaling-summary.csv")
    for path in draw(summary, args.charts_dir, args.chart_format):
        print(path)


if __name__ == "__main__":
    main()
