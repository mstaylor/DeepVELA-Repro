"""evaluation.resource_table recounts tool calls without waits and status checks and writes Table II's layout."""

import json

from evaluation.resource_table import CallKind, cells, classify_codex_call, counted_calls, render_latex


def exec_call(code, name="exec"):
    return {"type": "custom_tool_call", "name": name, "input": code}


def command(cmd):
    return 'const r = await tools.exec_command({cmd:' + json.dumps(cmd) + ',"yield_time_ms":1000});'


def test_wait_tool_is_a_wait():
    assert classify_codex_call(exec_call("{}", name="wait")) is CallKind.WAIT


def test_empty_write_stdin_polls_a_running_command():
    code = 'const r = await tools.write_stdin({session_id:5,chars:"",yield_time_ms:1000}); text(r.output);'
    assert classify_codex_call(exec_call(code)) is CallKind.POLL


def test_write_stdin_that_sends_input_is_work():
    code = 'const r = await tools.write_stdin({session_id:5,chars:"y\\n",yield_time_ms:1000});'
    assert classify_codex_call(exec_call(code)) is CallKind.WORK


def test_command_made_only_of_status_programs_is_a_status_check():
    code = command("ps -p 435498 -o pid,etime; tail -50 3d-unet/build.log || true")
    assert classify_codex_call(exec_call(code)) is CallKind.STATUS_CHECK


def test_command_that_runs_anything_else_is_work():
    code = command("tail -5 run.log && python run.py --accuracy")
    assert classify_codex_call(exec_call(code)) is CallKind.WORK


def test_patch_is_work():
    assert classify_codex_call(exec_call('const patch = "*** Begin Patch"; await tools.apply_patch(patch);')) \
        is CallKind.WORK


def test_counted_calls_leaves_out_waits_polls_and_status_checks(tmp_path):
    poll = 'await tools.write_stdin({session_id:5,chars:"",yield_time_ms:1000});'
    records = [{"type": "response_item", "payload": call} for call in (
        exec_call(command("python run.py")), exec_call(poll), exec_call("{}", name="wait"),
        exec_call(command("tail -5 run.log")), exec_call(command("ls")))]
    path = tmp_path / "rollout-1.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    assert counted_calls(path) == 2


def session(condition, arm, round_number, calls, tokens, seconds):
    return {"condition": condition, "arm": arm, "round": round_number, "calls": calls, "total": tokens,
            "wall_seconds": seconds}


def test_cells_average_trials_and_add_an_all_conditions_row():
    rows = [session("C0", "plain", 1, 10, 2e6, 600), session("C0", "plain", 1, 20, 4e6, 1200),
            session("C0", "plain", 2, 5, 1e6, 300), session("C1", "plain", 1, 30, 6e6, 1800),
            session("C1", "plain", 2, 15, 3e6, 900)]
    table = {(cell["condition"], cell["arm"]): cell for cell in cells(rows)}
    assert table[("C0", "plain")]["calls"] == (15.0, 5.0)
    assert table[("C0", "plain")]["tokens"] == (3.0, 1.0)
    assert table[("C0", "plain")]["minutes"] == (15.0, 5.0)
    assert table[("All", "plain")]["calls"] == (20.0, 10.0)


def test_latex_marks_reductions_green_and_increases_red():
    rows = [session("C0", "plain", 1, 10, 2e6, 600), session("C0", "plain", 2, 5, 3e6, 600)]
    latex = render_latex(cells(rows), caption="c", label="tab:x")
    assert r"\textcolor{reductiongreen}{-50\%}" in latex
    assert r"\textcolor{increasered}{+50\%}" in latex
    assert r"\textcolor{reductiongreen}{\textbf{-50\%}}" in latex
    assert "C0 Full reference & Prompt-Only" in latex