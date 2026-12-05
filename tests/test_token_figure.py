"""evaluation.token_figure turns sessions.csv into the token version of Fig. 4 and its tables."""

import csv

import pytest

from evaluation.token_figure import cell_stats, composition, inventory, load_sessions, percent_change, write_outputs

TOKENS = ("input_uncached", "cache_write", "cache_read", "output")


def session(condition, arm, trial, round_number, total, calls, failed=0):
    split = {"input_uncached": total // 10, "cache_write": total // 10, "cache_read": total // 2}
    split["output"] = total - sum(split.values())
    return {"condition": condition, "arm": arm, "trial": trial, "round": round_number, "tool_calls": calls,
            "failed_calls": failed, **split, "total": total}


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def sessions(tmp_path):
    rows = []
    for arm, fresh, prior in (("plain", 600, 300), ("skill", 1000, 800), ("builder-skill", 1200, 1200)):
        for trial, scale in ((1, 0.5), (2, 1.0), (3, 1.5)):
            rows.append(session("C0", arm, trial, 1, int(fresh * scale), int(10 * scale)))
            rows.append(session("C0", arm, trial, 2, int(prior * scale), int(5 * scale)))
    return load_sessions(write_csv(tmp_path / "sessions.csv", rows))


def test_cell_stats_give_mean_sample_std_and_count(sessions):
    stats = cell_stats(sessions, "total")
    assert stats[("C0", "plain", 1)] == {"mean": 600.0, "std": 300.0, "n": 3}


def test_percent_change_is_prior_against_fresh():
    assert percent_change(600.0, 300.0) == -50.0
    assert percent_change(0.0, 10.0) is None


def test_composition_splits_each_workflow_and_round_into_token_kinds(sessions):
    rows = {(r["arm"], r["round"]): r for r in composition(sessions)}
    fresh = rows[("plain", 1)]
    assert sum(fresh[name] for name in TOKENS) == fresh["total"] == 1800
    assert rows[("plain", 2)]["total"] == 900
    assert fresh["cache_read_share"] == pytest.approx(fresh["cache_read"] / fresh["total"])


def test_inventory_reports_mean_calls_and_tokens_per_session(sessions):
    rows = {(r["arm"], r["round"]): r for r in inventory(sessions)}
    assert rows[("skill", 1)]["sessions"] == 3
    assert rows[("skill", 1)]["tool_calls"] == pytest.approx(10.0)
    assert rows[("skill", 1)]["total"] == pytest.approx(1000.0)


def test_rows_without_a_numeric_total_are_refused(tmp_path):
    path = write_csv(tmp_path / "s.csv", [{**session("C0", "plain", 1, 1, 10, 1), "total": ""}])
    with pytest.raises(ValueError):
        load_sessions(path)


def test_write_outputs_saves_the_figure_and_tables(sessions, tmp_path):
    written = write_outputs(sessions, tmp_path / "charts", tmp_path / "tables", dpi=50)
    assert {p.name for p in written} >= {"fig4_tokens_calls.png", "token_composition.csv", "session_inventory.csv",
                                         "cell_spread.csv"}
    assert all(p.stat().st_size > 0 for p in written)


def test_sessions_the_usage_limit_cut_short_are_left_out(tmp_path):
    rows = [session("C0", "plain", 1, 1, 100, 4) | {"usage_limited": "False"},
            session("C0", "plain", 2, 1, 7, 1) | {"usage_limited": "True"}]
    assert [row["trial"] for row in load_sessions(write_csv(tmp_path / "s.csv", rows))] == [1]
