"""Draws the token version of Fig. 4 and writes its tables from the sessions table of evaluation.traces
(docs/vista-3d-unet-token-study-plan.md, Phase 7):

    python -m evaluation.token_figure sessions.csv --charts-dir <charts> --tables-dir <tables> [--dpi N]

The figure has two panels in the layout of the paper's Fig. 4: mean tool calls per session (top, the paper's own top
panel) and mean tokens per session (bottom), by condition and workflow. Each workflow has one bar, the "Fresh
workspace" (round one) mean pale behind the "Prior artifacts" (round two) mean, with the percent change below it.
Bars and dots show means only; the trial spread is in cell_spread.csv.
Sessions the harness plan's usage limit cut short are left out.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

TOKEN_KINDS = ("input_uncached", "cache_write", "cache_read", "output")
NUMERIC = ("tool_calls", "failed_calls", *TOKEN_KINDS, "total")
FRESH_ROUND, PRIOR_ROUND = 1, 2
WORKFLOWS = {"plain": ("Prompt-Only", "#a1a3a8"), "skill": ("Skill-guided", "#4285f4"),
             "builder-skill": ("Builder + Skill", "#12a07a")}
CONDITIONS = {"C0": "Full\nreference", "C1": "Software\nmasked", "C2": "Problem\nmasked", "C3": "Dataset\nmasked",
              "C4": "Metrics\nmasked", "C5": "Reference\nsolution masked", "C6": "Documentation\nmasked"}
FRESH_ALPHA = 0.35
PRIOR_SWATCH, FRESH_SWATCH = "#7a7a7a", "#d4d4d4"


def load_sessions(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="") as handle:
        for number, row in enumerate(csv.DictReader(handle), 2):
            if row.get("usage_limited") == "True":
                continue
            try:
                rows.append({**row, "round": int(row["round"]), "trial": int(row["trial"]),
                             **{name: float(row[name]) for name in NUMERIC}})
            except (KeyError, ValueError) as error:
                raise ValueError(f"{path}:{number} has no numeric {error}") from error
    return rows


def group(rows: list[dict], *keys: str) -> dict[tuple, list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return dict(groups)


def cell_stats(rows: list[dict], metric: str) -> dict[tuple, dict]:
    """Mean, sample standard deviation and session count per (condition, arm, round)."""
    return {cell: {"mean": statistics.fmean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                   "n": len(values)}
            for cell, members in group(rows, "condition", "arm", "round").items()
            for values in [[row[metric] for row in members]]}


def percent_change(fresh: float, prior: float) -> float | None:
    return None if fresh == 0 else round((prior - fresh) / fresh * 100, 1)


def composition(rows: list[dict]) -> list[dict]:
    """Token kinds summed over every session of a workflow and round, with each kind's share of the total."""
    table = []
    for (arm, round_number), members in sorted(group(rows, "arm", "round").items()):
        sums = {kind: sum(row[kind] for row in members) for kind in (*TOKEN_KINDS, "total")}
        shares = {f"{kind}_share": sums[kind] / sums["total"] if sums["total"] else 0.0 for kind in TOKEN_KINDS}
        table.append({"arm": arm, "round": round_number, "sessions": len(members), **sums, **shares})
    return table


def inventory(rows: list[dict]) -> list[dict]:
    """Mean calls and tokens per session for each workflow and round, in the form of the paper's Table XVIII."""
    return [{"arm": arm, "round": round_number, "sessions": len(members),
             **{name: statistics.fmean(row[name] for row in members) for name in NUMERIC}}
            for (arm, round_number), members in sorted(group(rows, "arm", "round").items())]


def ordered(present: set[str], known: dict[str, object]) -> list[str]:
    return [key for key in known if key in present] + sorted(present - set(known))


def draw_panel(ax, means: dict[tuple, dict], conditions: list[str], arms: list[str], ylabel: str, scale: float,
               unit: str) -> None:
    """One bar per workflow, as in the paper's Fig. 4: the fresh workspace mean pale behind, the prior artifacts
    mean solid in front, a filled dot at the fresh mean and a hollow dot at the prior mean."""
    gap = 0.8
    width = 1.0 / (len(arms) + gap)
    for c_index, condition in enumerate(conditions):
        for a_index, arm in enumerate(arms):
            color = WORKFLOWS.get(arm, (arm, "#888888"))[1]
            center = c_index + (a_index + 0.5) * width
            fresh = means.get((condition, arm, FRESH_ROUND))
            prior = means.get((condition, arm, PRIOR_ROUND))
            if fresh is not None:
                ax.bar(center, fresh["mean"] / scale, width * 0.92, color=color, alpha=FRESH_ALPHA, linewidth=0)
            if prior is not None:
                ax.bar(center, prior["mean"] / scale, width * 0.92, color=color, linewidth=0)
            if fresh is not None:
                ax.plot(center, fresh["mean"] / scale, "o", color="black", markersize=4, zorder=3)
            if prior is not None:
                ax.plot(center, prior["mean"] / scale, "o", markerfacecolor="white", markeredgecolor="black",
                        markersize=4, zorder=3)
            if fresh is not None and prior is not None:
                change = percent_change(fresh["mean"], prior["mean"])
                if change is not None:
                    ax.text(center, -0.025, f"{change:+.0f}%", transform=ax.get_xaxis_transform(),
                            ha="center", va="top", fontsize=6.5, color="#555555")
    centers = [c + len(arms) * width / 2 for c in range(len(conditions))]
    ax.set_xticks(centers, [CONDITIONS.get(c, c) for c in conditions])
    ax.tick_params(axis="x", length=0, pad=16, labelsize=9)
    ax.set_xlim(-gap * width / 2, len(conditions) - gap * width / 2)
    ax.set_ylabel(f"{ylabel} ({unit})" if unit else ylabel)
    ax.set_ylim(bottom=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def draw_figure(rows: list[dict], output: Path, dpi: int) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    conditions = ordered({row["condition"] for row in rows}, CONDITIONS)
    arms = ordered({row["arm"] for row in rows}, WORKFLOWS)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 8.5), facecolor="white")
    draw_panel(top, cell_stats(rows, "tool_calls"), conditions, arms, "Tool calls per session", 1, "")
    draw_panel(bottom, cell_stats(rows, "total"), conditions, arms, "Tokens per session", 1e6, "millions")
    handles = [Patch(facecolor=WORKFLOWS.get(arm, (arm, "#888888"))[1], label=WORKFLOWS.get(arm, (arm,))[0])
               for arm in arms]
    handles += [Patch(facecolor=PRIOR_SWATCH, label="Prior artifacts"),
                Patch(facecolor=FRESH_SWATCH, label="Fresh workspace")]
    for ax in (top, bottom):
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=len(handles), frameon=False,
                  fontsize=9, handlelength=1.6)
    fig.tight_layout(h_pad=2.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    return output


def write_table(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    return path


def spread(rows: list[dict]) -> list[dict]:
    totals, calls = cell_stats(rows, "total"), cell_stats(rows, "tool_calls")
    return [{"condition": c, "arm": a, "round": r, "sessions": totals[(c, a, r)]["n"],
             "tokens_mean": totals[(c, a, r)]["mean"], "tokens_std": totals[(c, a, r)]["std"],
             "calls_mean": calls[(c, a, r)]["mean"], "calls_std": calls[(c, a, r)]["std"]}
            for (c, a, r) in sorted(totals)]


def write_outputs(rows: list[dict], charts_dir: Path, tables_dir: Path, dpi: int) -> list[Path]:
    return [draw_figure(rows, charts_dir / "fig4_tokens_calls.png", dpi),
            write_table(tables_dir / "token_composition.csv", composition(rows)),
            write_table(tables_dir / "session_inventory.csv", inventory(rows)),
            write_table(tables_dir / "cell_spread.csv", spread(rows))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sessions", type=Path)
    parser.add_argument("--charts-dir", type=Path, required=True)
    parser.add_argument("--tables-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, required=True)
    args = parser.parse_args()
    for path in write_outputs(load_sessions(args.sessions), args.charts_dir, args.tables_dir, args.dpi):
        print(path)


if __name__ == "__main__":
    main()
