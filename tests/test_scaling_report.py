"""hpc/vista/3d-unet-scaling/report.py summarizes the scaling executions."""

import importlib.util
import json
from pathlib import Path

import pytest

REPORT = Path(__file__).resolve().parents[1] / "hpc/vista/3d-unet-scaling/report.py"
spec = importlib.util.spec_from_file_location("scaling_report", REPORT)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

HEADER = "mode\tnodes\tjob\texecution\twarmup\twall_s\tranks_s\tmerge_s\tevaluation_s\tmean\tkidney\ttumor\tvalid\n"


def row(mode, nodes, execution, wall, warmup=0, valid=1, ranks=None):
    ranks = wall / 2 if ranks is None else ranks
    return (f"{mode}\t{nodes}\t9{nodes}\t{execution}\t{warmup}\t{wall}\t{ranks}\t1.0\t{wall / 2 - 1}"
            f"\t0.86167\t0.9347\t0.7887\t{valid}\n")


def executions(tmp_path, rows):
    path = tmp_path / "executions.tsv"
    path.write_text(HEADER + "".join(rows))
    return path


def test_warmup_and_invalid_executions_are_left_out_of_the_statistics(tmp_path):
    path = executions(tmp_path, [row("strong", 1, 1, 999.0, warmup=1), row("strong", 1, 2, 100.0),
                                 row("strong", 1, 3, 110.0), row("strong", 1, 4, 5.0, valid=0)])
    summary = report.summarize(report.read_executions(path))
    assert summary[("strong", 1)]["wall_s"]["mean"] == pytest.approx(105.0)
    assert summary[("strong", 1)]["wall_s"]["std"] == pytest.approx(7.0710678)
    assert summary[("strong", 1)]["measured"] == 2


def test_strong_speedup_and_efficiency_are_relative_to_one_node(tmp_path):
    path = executions(tmp_path, [row("strong", 1, 2, 100.0), row("strong", 1, 3, 100.0),
                                 row("strong", 4, 2, 40.0), row("strong", 4, 3, 40.0)])
    summary = report.summarize(report.read_executions(path))
    assert summary[("strong", 4)]["speedup"] == pytest.approx(2.5)
    assert summary[("strong", 4)]["efficiency"] == pytest.approx(0.625)


def test_weak_efficiency_is_one_node_time_over_n_node_time(tmp_path):
    path = executions(tmp_path, [row("weak", 1, 2, 100.0), row("weak", 1, 3, 100.0),
                                 row("weak", 8, 2, 125.0), row("weak", 8, 3, 125.0)])
    summary = report.summarize(report.read_executions(path))
    assert summary[("weak", 8)]["efficiency"] == pytest.approx(0.8)


def test_imbalance_is_the_slowest_rank_over_the_mean_rank(tmp_path):
    exec_dir = tmp_path / "strong" / "N2" / "job92-exec2"
    for rank, seconds in enumerate((30.0, 50.0)):
        (exec_dir / f"plain-rank{rank}").mkdir(parents=True)
        (exec_dir / f"plain-rank{rank}" / "rank_time.json").write_text(json.dumps({"rank": rank, "seconds": seconds}))
    assert report.rank_imbalance(tmp_path, "strong", 2, "92", 2) == pytest.approx(1.25)


def test_a_configuration_with_no_valid_measured_execution_is_absent(tmp_path):
    path = executions(tmp_path, [row("strong", 1, 1, 100.0, warmup=1)])
    assert report.summarize(report.read_executions(path)) == {}
