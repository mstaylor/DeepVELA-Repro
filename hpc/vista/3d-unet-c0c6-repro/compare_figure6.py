"""Draws the A100 and Vista Figure 6 panels one above the other on a shared y axis, with the VelaBench bars function.

    python compare_figure6.py --vela-scripts ~/VelaBench/archive/scripts \
        --platform "A100" results/c0c6-vista/a100 v4 v5 \
        --platform "Vista GH200" results/c0c6-vista v1 v2 \
        --font-dir FONTS --output-dir charts/c0c6-vista

Each platform directory holds mlperf-c0-c6-counts-{v}.xlsx and mlperf-reference-error-incidents-{v}.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vela-scripts", type=Path, required=True)
    parser.add_argument("--platform", nargs=4, action="append", required=True,
                        metavar=("LABEL", "DIR", "BEFORE", "AFTER"))
    parser.add_argument("--font-dir", type=Path)
    parser.add_argument("--font-family", default="Carlito")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="mlperf-c0-c6-a100-vs-vista")
    args = parser.parse_args()
    sys.path.insert(0, str(args.vela_scripts))
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager
    import plot_mlperf_c0_c6_before_after_artifacts as figure

    if args.font_dir:
        for path in sorted(args.font_dir.glob("*.ttf")):
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({"font.family": args.font_family, "font.size": 9, "pdf.fonttype": 42,
                         "hatch.linewidth": .6, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": .6, "axes.edgecolor": "#303030"})

    data = []
    for label, directory, before, after in args.platform:
        root = Path(directory)
        figure.workbook = lambda v, root=root: root / f"mlperf-c0-c6-counts-{v}.xlsx"
        figure.incidents = lambda v, root=root: root / f"mlperf-reference-error-incidents-{v}.json"
        figure.VERSIONS.clear()
        figure.VERSIONS.update({before: "Before artifacts", after: "After artifacts"})
        data.append((label, dict(figure.VERSIONS), figure.tool_calls(), figure.implementation_errors()))

    metrics = {"tool-calls": (2, "Tool calls per session", 10),
               "implementation-contract": (3, "Implementation contract\nerrors per session", .5)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    real_subplots = plt.subplots
    for name, (index, ylabel, step) in metrics.items():
        top = 1.04 * max(max(np.mean(n) for n in entry[index].values()) for entry in data)
        canvas, axes = real_subplots(len(data), 1, figsize=(7.0, 2.6 * len(data)))
        axes = np.atleast_1d(axes)
        for ax, entry in zip(axes, data):
            label, versions = entry[0], entry[1]
            figure.VERSIONS.clear()
            figure.VERSIONS.update(versions)
            plt.subplots = lambda figsize, ax=ax: (canvas, ax)
            figure.bars(entry[index], ylabel, top, np.arange(0, top + 1e-9, step))
            ax.set_title(label, loc="left", fontsize=10, fontweight="bold", pad=22)
        plt.subplots = real_subplots
        canvas.tight_layout(h_pad=1.5)
        for suffix in ("pdf", "png"):
            path = args.output_dir / f"{args.prefix}-{name}.{suffix}"
            canvas.savefig(path, bbox_inches="tight", pad_inches=.04, dpi=200)
            print(path)


if __name__ == "__main__":
    main()
