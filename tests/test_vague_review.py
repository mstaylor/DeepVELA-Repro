"""evaluation.vague_review resolves rule-labelled vague failures with a judge, as a sensitivity check beside Figure 6."""

import pytest

from evaluation.vague_review import counted_records, decide, review, review_prompt

ROOTS = {
    "vague": {"cause": "Agent", "counted": "no", "definition": "output does not show the cause"},
    "nonexistent-selected-path": {"cause": "Agent", "counted": "yes", "definition": "agent names a missing path"},
    "platform-limit": {"cause": "Environment", "counted": "no", "definition": "the platform refuses the call"},
}


def error(id_, root="vague", condition="C0", arm="plain", trial=1, activity="Reproduction", ordinal=2):
    return {"id": id_, "condition": condition, "arm": arm, "trial": trial, "root_cause": root,
            "cause": ROOTS[root]["cause"], "activity": activity, "ordinal": ordinal, "trace": "t.jsonl",
            "command": "./reproduce.sh", "quote": "x"}


CALLS = [{"ordinal": 1, "input": "ls", "output": "a"},
         {"ordinal": 2, "input": "./reproduce.sh", "output": "Traceback\nFileNotFoundError: /ws/out/data.pkl"},
         {"ordinal": 3, "input": "mkdir -p /ws/out", "output": ""}]


def test_prompt_shows_the_failed_call_the_calls_after_it_and_every_root_cause():
    prompt, context = review_prompt(error("E1-001"), CALLS, ROOTS, following=1)
    assert "FileNotFoundError: /ws/out/data.pkl" in context and "mkdir -p /ws/out" in context
    assert "call 1 " not in context and "call 2 " in context and "call 3 " in context
    assert all(root in prompt for root in ROOTS)


def test_a_known_root_cause_with_a_quote_from_the_context_is_accepted():
    context = review_prompt(error("E1-001"), CALLS, ROOTS)[1]
    decision = decide({"root_cause": "nonexistent-selected-path", "quote": "FileNotFoundError: /ws/out/data.pkl",
                       "reason": "missing output path"}, context, ROOTS)
    assert decision["root_cause"] == "nonexistent-selected-path" and decision["resolved"]


@pytest.mark.parametrize("answer", [
    {"root_cause": "made-up-cause", "quote": "FileNotFoundError", "reason": "r"},
    {"root_cause": "nonexistent-selected-path", "quote": "text that is not in the trace", "reason": "r"},
    {"root_cause": "vague", "quote": "", "reason": "the output does not show it"},
    None,
])
def test_an_unknown_cause_an_unfound_quote_or_no_answer_stays_vague(answer):
    context = review_prompt(error("E1-001"), CALLS, ROOTS)[1]
    decision = decide(answer, context, ROOTS)
    assert decision["root_cause"] == "vague" and not decision["resolved"]


def test_only_vague_errors_are_sent_to_the_judge():
    asked = []
    def ask(prompt):
        asked.append(prompt)
        return {"root_cause": "nonexistent-selected-path", "quote": "FileNotFoundError", "reason": "r"}
    reviewed = review([error("E1-001"), error("E1-002", root="nonexistent-selected-path")], lambda trace: CALLS, ask)
    assert list(reviewed) == ["E1-001"] and len(asked) == 1


def test_previously_reviewed_errors_are_not_asked_again():
    def ask(prompt):
        raise AssertionError("asked again")
    done = {"E1-001": {"root_cause": "vague", "resolved": False}}
    assert review([error("E1-001")], lambda trace: CALLS, ask, done=done) == done


def test_counting_takes_agent_reproduction_counted_causes_once_per_session_and_cause():
    errors = [error("E1-001", root="nonexistent-selected-path"), error("E1-002", root="nonexistent-selected-path"),
              error("E1-003", root="nonexistent-selected-path", activity="Inspection"),
              error("E1-004", root="platform-limit"), error("E1-005")]
    assert counted_records(errors, ROOTS) == {("C0", "plain", 1, "nonexistent-selected-path")}


def test_review_decisions_replace_the_rule_label_when_counting():
    errors = [error("E1-001", trial=2), error("E1-002", trial=3)]
    reviewed = {"E1-001": {"root_cause": "nonexistent-selected-path", "resolved": True},
                "E1-002": {"root_cause": "platform-limit", "resolved": True}}
    assert counted_records(errors, ROOTS) == set()
    assert counted_records(errors, ROOTS, reviewed) == {("C0", "plain", 2, "nonexistent-selected-path")}
