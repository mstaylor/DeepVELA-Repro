"""evaluation.study plans, prepares and submits one round of the token study."""

import json
from datetime import datetime

import pytest

from evaluation.study import StudyError, feed, plan_round, prepare_round, read_plan, reopen_limited, run_pool


def write_plan(path, cells):
    path.write_text("".join(json.dumps(c) + "\n" for c in cells))
    return path


def test_round_one_plan_is_trial_major_and_covers_every_cell():
    plan = plan_round(1, ["c0", "c1"], ["plain", "skill"], [1, 2], "3d-unet-kits19-vista-{condition}")
    assert len(plan) == 8
    assert [c["trial"] for c in plan] == [1, 1, 1, 1, 2, 2, 2, 2]
    assert plan[0] == {"condition": "C0", "arm": "plain", "trial": 1, "round": 1,
                       "task_id": "3d-unet-kits19-vista-c0", "prior_run": None, "run": None}


def test_round_two_plan_repeats_each_round_one_session_from_its_run():
    manifest = [{"run": "t-c0/plain-1", "condition": "C0", "arm": "plain", "trial": 1, "round": 1, "job_id": "9",
                 "task_id": "t-c0"}]
    [cell] = plan_round(2, [], [], [], "unused-{condition}", prior_manifest=manifest)
    assert (cell["round"], cell["prior_run"], cell["task_id"], cell["arm"]) == (2, "t-c0/plain-1", "t-c0", "plain")


def test_round_two_needs_round_one_sessions():
    with pytest.raises(StudyError):
        plan_round(2, ["c0"], ["plain"], [1], "t-{condition}")


def test_prepare_round_records_each_run_and_resumes_without_repeating(tmp_path):
    runs = tmp_path / "runs"
    plan_path = write_plan(tmp_path / "plan.jsonl", plan_round(1, ["c0"], ["plain", "skill"], [1], "t-{condition}"))
    prepared = []

    def prepare_cell(cell):
        prepared.append(cell["arm"])
        if len(prepared) == 2 and not (tmp_path / "resumed").exists():
            raise RuntimeError("interrupted")
        run = runs / cell["task_id"] / f"{cell['arm']}-x"
        run.mkdir(parents=True)
        return run

    with pytest.raises(RuntimeError):
        prepare_round(plan_path, prepare_cell, runs)
    assert [c["run"] for c in read_plan(plan_path)] == ["t-c0/plain-x", None]
    (tmp_path / "resumed").touch()
    prepare_round(plan_path, prepare_cell, runs)
    assert prepared == ["plain", "skill", "skill"]
    assert [c["run"] for c in read_plan(plan_path)] == ["t-c0/plain-x", "t-c0/skill-x"]


def prepared_plan(n):
    return [{"condition": "C0", "arm": "plain", "trial": t, "round": 1, "task_id": "t-c0", "prior_run": None,
             "run": f"t-c0/plain-{t}"} for t in range(1, n + 1)]


def test_feed_keeps_the_queue_at_the_limit_and_records_job_ids(tmp_path):
    queue, submitted, sleeps = [], [], []

    def submit(cell):
        queue.append(cell["run"])
        submitted.append(cell["run"])
        return str(100 + len(submitted))

    def wait(seconds):
        sleeps.append(seconds)
        queue.pop(0)

    manifest = tmp_path / "round-1.jsonl"
    feed(prepared_plan(5), manifest, submit, lambda: len(queue), max_submitted=2, poll_seconds=30, sleep=wait)
    entries = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert [e["job_id"] for e in entries] == ["101", "102", "103", "104", "105"]
    assert set(entries[0]) >= {"run", "condition", "arm", "trial", "round", "job_id"}
    assert sleeps == [30, 30, 30]


def test_feed_resumes_after_the_sessions_already_submitted(tmp_path):
    manifest = tmp_path / "round-1.jsonl"
    plan = prepared_plan(3)
    manifest.write_text(json.dumps({**plan[0], "job_id": "7"}) + "\n")
    submitted = []
    feed(plan, manifest, lambda c: submitted.append(c["run"]) or "8", lambda: 0, max_submitted=5, poll_seconds=1,
         sleep=lambda s: None)
    assert submitted == ["t-c0/plain-2", "t-c0/plain-3"]


def test_feed_refuses_cells_that_were_not_prepared(tmp_path):
    plan = prepared_plan(1)
    plan[0]["run"] = None
    with pytest.raises(StudyError):
        feed(plan, tmp_path / "m.jsonl", lambda c: "1", lambda: 0, max_submitted=1, poll_seconds=1, sleep=lambda s: None)


class FakeSession:
    def __init__(self, run, ticks):
        self.run, self.ticks = run, ticks

    def poll(self):
        self.ticks -= 1
        return 0 if self.ticks <= 0 else None


class FakeNode:
    def __init__(self, ticks=2):
        self.ticks, self.started, self.sessions, self.peak, self.now = ticks, [], [], 0, 0.0

    def start(self, cell):
        self.started.append(cell["run"])
        self.sessions.append(FakeSession(cell["run"], self.ticks))
        self.peak = max(self.peak, sum(s.ticks > 0 for s in self.sessions))
        return self.sessions[-1]

    def sleep(self, seconds):
        self.now += seconds


def pool(tmp_path, node, cells, slots=2, session_seconds=100, budget_seconds=10_000, limited=lambda cell: False):
    manifest = tmp_path / "round-1.jsonl"
    run_pool(cells, manifest, node.start, "77", slots=slots, poll_seconds=10, session_seconds=session_seconds,
             budget_seconds=budget_seconds, clock=lambda: node.now, sleep=node.sleep, limited=limited)
    return [json.loads(line) for line in manifest.read_text().splitlines()] if manifest.exists() else []


def test_the_pool_runs_at_most_its_slots_at_once_in_plan_order(tmp_path):
    node = FakeNode()
    entries = pool(tmp_path, node, prepared_plan(5), slots=2)
    assert node.started == [f"t-c0/plain-{t}" for t in range(1, 6)]
    assert node.peak == 2
    assert [e["job_id"] for e in entries] == ["77.1", "77.2", "77.3", "77.4", "77.5"]


def test_the_pool_returns_only_after_every_session_it_started_has_ended(tmp_path):
    node = FakeNode(ticks=4)
    pool(tmp_path, node, prepared_plan(3), slots=3)
    assert all(s.ticks <= 0 for s in node.sessions)


def test_the_pool_starts_no_session_that_cannot_finish_before_the_job_ends(tmp_path):
    node = FakeNode(ticks=3)
    entries = pool(tmp_path, node, prepared_plan(5), slots=1, session_seconds=100, budget_seconds=130)
    assert [e["run"] for e in entries] == ["t-c0/plain-1", "t-c0/plain-2"]


def test_the_pool_starts_nothing_more_once_a_session_hits_the_usage_limit(tmp_path):
    node = FakeNode()
    pool(tmp_path, node, prepared_plan(5), slots=1, limited=lambda cell: cell["run"] == "t-c0/plain-2")
    assert node.started == ["t-c0/plain-1", "t-c0/plain-2"]


def test_the_pool_skips_sessions_already_in_the_manifest(tmp_path):
    plan = prepared_plan(3)
    (tmp_path / "round-1.jsonl").write_text(json.dumps({**plan[0], "job_id": "5.1"}) + "\n")
    node = FakeNode()
    pool(tmp_path, node, plan)
    assert node.started == ["t-c0/plain-2", "t-c0/plain-3"]


def test_the_pool_skips_a_session_another_pool_claimed_after_it_started(tmp_path):
    plan = prepared_plan(3)
    manifest = tmp_path / "round-1.jsonl"
    node = FakeNode()
    own_start = node.start

    def start_while_another_pool_claims_the_next(cell):
        if cell["run"] == "t-c0/plain-1":
            with manifest.open("a") as handle:
                handle.write(json.dumps({**plan[1], "job_id": "88.1"}) + "\n")
        return own_start(cell)

    node.start = start_while_another_pool_claims_the_next
    entries = pool(tmp_path, node, plan, slots=3)
    assert node.started == ["t-c0/plain-1", "t-c0/plain-3"]
    assert sorted(e["run"] for e in entries) == ["t-c0/plain-1", "t-c0/plain-2", "t-c0/plain-3"]


def test_the_pool_refuses_cells_that_were_not_prepared(tmp_path):
    plan = prepared_plan(1)
    plan[0]["run"] = None
    with pytest.raises(StudyError):
        pool(tmp_path, FakeNode(), plan)


def test_a_round_two_cell_waits_for_its_round_one_session_to_finish(tmp_path):
    from evaluation.study import check_prior_finished
    cell = {"prior_run": "t-c0/plain-1"}
    (tmp_path / "t-c0/plain-1").mkdir(parents=True)
    with pytest.raises(StudyError, match="has not finished"):
        check_prior_finished(tmp_path, cell)
    (tmp_path / "t-c0/plain-1/session.json").write_text("{}")
    check_prior_finished(tmp_path, cell)
    check_prior_finished(tmp_path, {"prior_run": None})


def test_the_job_id_is_read_past_a_site_banner_on_sbatch_output():
    from evaluation.study import parse_job_id
    banner = "-----\n  Welcome to the Vista Supercomputer\n-----\n\n--> Verifying valid submit host (login1)...OK\n"
    assert parse_job_id(banner + "1169690\n") == "1169690"
    assert parse_job_id("1169690;vista\n") == "1169690"
    with pytest.raises(StudyError):
        parse_job_id(banner)


def limited_round(tmp_path, logs):
    runs = tmp_path / "runs"
    cells, entries = [], []
    for number, (log, exit_code) in enumerate(logs):
        run = f"t-c0/plain-{number}"
        (runs / run).mkdir(parents=True)
        (runs / run / "agent.log").write_text(log)
        if exit_code is not None:
            (runs / run / "session.json").write_text(json.dumps({"exit_code": exit_code}))
        cell = {"condition": "C0", "arm": "plain", "trial": number + 1, "round": 1, "task_id": "t-c0",
                "prior_run": None, "run": run}
        cells.append(cell)
        entries.append({**cell, "job_id": str(number)})
    return runs, write_plan(tmp_path / "plan.jsonl", cells), write_plan(tmp_path / "manifest.jsonl", entries)


NOW = datetime(2026, 11, 26, 21, 0)
LIMIT = "ERROR: You've hit your usage limit. Upgrade to Pro or try again at {}.\n"


def test_nothing_is_reopened_while_a_session_is_still_running(tmp_path):
    runs, plan, manifest = limited_round(tmp_path, [(LIMIT.format("9:50 PM"), 1), ("working\n", None)])
    assert reopen_limited(plan, manifest, runs, NOW, 300, 1800)["state"] == "pending"
    assert all(cell["run"] for cell in read_plan(plan))


def test_a_session_cut_short_by_the_usage_limit_is_set_aside_and_its_cell_reopened(tmp_path):
    runs, plan, manifest = limited_round(tmp_path, [("done\n", 0), (LIMIT.format("9:50 PM"), 1)])
    status = reopen_limited(plan, manifest, runs, NOW, 300, 1800)
    assert (status["state"], status["retry_in_seconds"]) == ("limited", 50 * 60 + 300)
    assert [cell["run"] for cell in read_plan(plan)] == ["t-c0/plain-0", None]
    assert [entry["run"] for entry in read_plan(manifest)] == ["t-c0/plain-0"]
    assert (runs / "t-c0_replaced/plain-1/agent.log").is_file() and not (runs / "t-c0/plain-1").exists()


def test_the_reset_time_is_read_from_the_experiments_launcher_log(tmp_path):
    runs, plan, manifest = limited_round(tmp_path, [("launch started\n", 1)])
    (runs / "t-c0/plain-0/codex-exec.log").write_text(LIMIT.format("9:50 PM"))
    status = reopen_limited(plan, manifest, runs, NOW, 300, 1800)
    assert (status["state"], status["retry_in_seconds"]) == ("limited", 50 * 60 + 300)


def test_a_reset_time_already_long_past_means_the_next_day(tmp_path):
    runs, plan, manifest = limited_round(tmp_path, [(LIMIT.format("12:50 AM"), 1)])
    assert reopen_limited(plan, manifest, runs, NOW, 0, 1800)["retry_in_seconds"] == 3 * 3600 + 50 * 60


def test_a_limit_without_a_reset_time_waits_the_fallback(tmp_path):
    runs, plan, manifest = limited_round(tmp_path, [("ERROR: usage limit reached\n", 1)])
    assert reopen_limited(plan, manifest, runs, NOW, 300, 1800)["retry_in_seconds"] == 1800


def test_a_session_that_failed_on_its_own_is_kept_as_a_study_result(tmp_path):
    runs, plan, manifest = limited_round(tmp_path, [("gave up\n", 1), ("done\n", 0)])
    status = reopen_limited(plan, manifest, runs, NOW, 300, 1800)
    assert (status["state"], status["nonzero"]) == ("done", ["t-c0/plain-0"])
    assert all(cell["run"] for cell in read_plan(plan))


def test_a_round_with_cells_not_yet_submitted_is_not_done(tmp_path):
    runs, plan, manifest = limited_round(tmp_path, [("done\n", 0), ("done\n", 0)])
    manifest.write_text(manifest.read_text().splitlines()[0] + "\n")
    assert reopen_limited(plan, manifest, runs, NOW, 300, 1800)["state"] == "unsubmitted"
