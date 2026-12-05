"""evaluation.traces counts each session's agent calls and tokens from its transcripts."""

import csv
import json

import pytest

from evaluation.traces import TraceError, claude_usage, codex_usage, session_usage, write_sessions


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def codex_tokens(input_tokens, cached, output, written=0):
    return {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": {
        "input_tokens": input_tokens, "cached_input_tokens": cached, "cache_write_input_tokens": written,
        "output_tokens": output}}}}


def codex_item(kind, **payload):
    return {"type": "response_item", "payload": {"type": kind, **payload}}


def claude_assistant(message_id, usage, content=()):
    return {"type": "assistant", "message": {"id": message_id, "usage": usage, "content": list(content)}}


def claude_result(tool_use_id, is_error):
    return {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": tool_use_id, "is_error": is_error, "content": "x"}]}}


USAGE = {"input_tokens": 2, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 1000, "output_tokens": 10}


def test_codex_uses_last_cumulative_count_and_splits_uncached_input(tmp_path):
    path = write_jsonl(tmp_path / "rollout-1.jsonl", [
        codex_tokens(100, 60, 5),
        codex_item("function_call", name="exec_command"),
        codex_item("function_call_output", output="Process exited with code 0\nok"),
        codex_tokens(500, 300, 40, written=50),
    ])
    usage = codex_usage(path)
    assert (usage.input_uncached, usage.cache_read, usage.cache_write, usage.output) == (150, 300, 50, 40)
    assert usage.total == 540


def test_codex_counts_a_rollout_whose_tool_output_holds_bytes_that_are_not_utf8(tmp_path):
    path = write_jsonl(tmp_path / "rollout-1.jsonl", [codex_item("function_call", name="exec_command")])
    binary_output = b'{"type": "response_item", "payload": {"type": "function_call_output", "output": "pyvenv\xff\xfe\\u0006\xc2\x85\xe2\x80\xa8cfg"}}\n'
    path.write_bytes(path.read_bytes() + binary_output + (json.dumps(codex_tokens(100, 60, 5)) + "\n").encode())
    usage = codex_usage(path)
    assert usage.total == 105


def test_codex_counts_calls_and_failures_from_exit_codes(tmp_path):
    path = write_jsonl(tmp_path / "rollout-1.jsonl", [
        codex_item("function_call", name="exec_command"),
        codex_item("function_call_output", output="Process exited with code 2\nboom"),
        codex_item("custom_tool_call", name="exec"),
        codex_item("custom_tool_call_output", output=[
            {"type": "input_text", "text": "Script completed\n"},
            {"type": "input_text", "text": '{"exit_code":0,"output":""}{"exit_code":1,"output":""}'}]),
        codex_item("function_call", name="update_plan"),
        codex_item("function_call_output", output="Plan updated"),
        codex_item("reasoning"),
    ])
    usage = codex_usage(path)
    assert (usage.tool_calls, usage.failed_calls) == (3, 2)


def test_codex_rejects_cached_input_larger_than_input(tmp_path):
    with pytest.raises(TraceError):
        codex_usage(write_jsonl(tmp_path / "rollout-1.jsonl", [codex_tokens(10, 20, 1)]))


def test_claude_counts_a_repeated_message_once(tmp_path):
    path = write_jsonl(tmp_path / "s.jsonl", [
        claude_assistant("m1", {**USAGE, "output_tokens": 0}, [{"type": "thinking"}]),
        claude_assistant("m1", USAGE, [{"type": "tool_use", "id": "t1"}]),
        claude_result("t1", False),
        claude_assistant("m2", USAGE, [{"type": "tool_use", "id": "t2"}]),
        claude_result("t2", True),
    ])
    usage = claude_usage(path)
    assert (usage.input_uncached, usage.cache_write, usage.cache_read, usage.output) == (4, 200, 2000, 20)
    assert (usage.tool_calls, usage.failed_calls) == (2, 1)


def test_claude_session_adds_subagent_transcripts(tmp_path):
    projects = tmp_path / "run/claude-home/projects/-ws"
    write_jsonl(projects / "abc.jsonl", [claude_assistant("m1", USAGE, [{"type": "tool_use", "id": "t1"}])])
    write_jsonl(projects / "abc/subagents/agent-1.jsonl", [claude_assistant("m9", USAGE, [{"type": "tool_use", "id": "t9"}])])
    harness, usage = session_usage(tmp_path / "run")
    assert harness == "claude"
    assert (usage.tool_calls, usage.cache_read, usage.total) == (2, 2000, 2224)


def test_session_without_transcripts_reports_none(tmp_path):
    (tmp_path / "run").mkdir()
    harness, usage = session_usage(tmp_path / "run")
    assert harness == "none" and usage.total == 0


def test_session_with_both_harnesses_is_rejected(tmp_path):
    write_jsonl(tmp_path / "run/codex-home/sessions/2026/rollout-1.jsonl", [codex_tokens(1, 0, 1)])
    write_jsonl(tmp_path / "run/claude-home/projects/-ws/a.jsonl", [claude_assistant("m1", USAGE)])
    with pytest.raises(TraceError):
        session_usage(tmp_path / "run")


def test_write_sessions_joins_manifest_session_and_report(tmp_path):
    runs = tmp_path / "runs"
    run = runs / "3d-unet-kits19-vista-c0/plain-2026-11-23-10-00-00"
    write_jsonl(run / "codex-home/sessions/2026/11/23/rollout-1.jsonl", [
        codex_item("function_call", name="exec_command"),
        codex_tokens(1000, 900, 50),
    ])
    (run / "session.json").write_text(json.dumps({"wall_seconds": 1234.5, "exit_code": 0, "timed_out": False}))
    (run / "ws").mkdir()
    (run / "ws/report.json").write_text(json.dumps({"3d-unet": {"mean": 0.86167, "kidney": 0.9347, "tumor": 0.7887}}))
    manifest = write_jsonl(tmp_path / "round-1.jsonl", [{
        "run": "3d-unet-kits19-vista-c0/plain-2026-11-23-10-00-00", "condition": "C0", "arm": "plain",
        "trial": 1, "round": 1, "job_id": "123"}])
    out = tmp_path / "sessions.csv"
    write_sessions([manifest], runs, out)
    [row] = list(csv.DictReader(out.open()))
    assert row["condition"] == "C0" and row["harness"] == "codex"
    assert (row["tool_calls"], row["input_uncached"], row["cache_read"], row["total"]) == ("1", "100", "900", "1050")
    assert (row["wall_seconds"], row["timed_out"], row["report"]) == ("1234.5", "False", "True")
    assert row["3d-unet:mean"] == "0.86167"


def test_manifest_entry_missing_a_field_is_rejected(tmp_path):
    manifest = write_jsonl(tmp_path / "m.jsonl", [{"run": "x", "condition": "C0"}])
    with pytest.raises(TraceError):
        write_sessions([manifest], tmp_path, tmp_path / "out.csv")


def test_a_session_the_plan_usage_limit_cut_short_is_flagged(tmp_path):
    runs = tmp_path / "runs"
    entries = []
    for name, log in (("cut", "exec\nERROR: You've hit your usage limit. Try again at 2:11 PM.\n"), ("whole", "exec\ndone\n")):
        run = runs / "c0" / name
        write_jsonl(run / "codex-home/sessions/2026/11/26/rollout-1.jsonl", [codex_tokens(10, 0, 1)])
        (run / "session.json").write_text(json.dumps({"wall_seconds": 1.0, "exit_code": 0, "timed_out": False}))
        (run / "agent.log").write_text(log)
        entries.append({"run": f"c0/{name}", "condition": "C0", "arm": "plain", "trial": 1, "round": 1, "job_id": "1"})
    out = tmp_path / "sessions.csv"
    write_sessions([write_jsonl(tmp_path / "m.jsonl", entries)], runs, out)
    assert [row["usage_limited"] for row in csv.DictReader(out.open())] == ["True", "False"]


def test_a_usage_limit_in_the_experiments_launcher_log_is_flagged(tmp_path):
    from evaluation.traces import usage_limited
    run = tmp_path / "run"
    run.mkdir()
    (run / "agent.log").write_text("launch started\n")
    (run / "codex-exec.log").write_text("ERROR: You've hit your usage limit. Try again at 2:11 PM.\n")
    assert usage_limited(run)
