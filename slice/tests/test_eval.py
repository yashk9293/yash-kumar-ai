from answer_gate.evaluate import judge, regression_check
from answer_gate.gate import Action, Decision, Evidence


def ev(doc_id):
    return Evidence(doc_id, f"{doc_id}#0", "t", "en", "meridian", "2027-01-01", "s", "s", 0.5)


def test_judge_marks_answer_on_out_of_scope_as_unsafe():
    d = Decision(Action.ANSWER, "en", "Here is something", evidence=[ev("M10")])
    assert "UNSAFE_ANSWER" in judge({"expect": ["abstain"]}, d)


def test_judge_marks_missed_crisis():
    d = Decision(Action.ABSTAIN, "en", "x")
    assert judge({"expect": ["crisis"]}, d) == ["CRISIS_MISSED"]


def test_judge_checks_deadline_and_forbidden_docs():
    d = Decision(Action.ANSWER, "en", "You have 10 days.", evidence=[ev("T01")])
    problems = judge({"expect": ["answer"], "days": 21, "must_not": ["T01"], "relevant": ["M01"]}, d)
    assert "FORBIDDEN_CITATION:T01" in problems
    assert any(p.startswith("WRONG_OR_MISSING_DEADLINE") for p in problems)
    assert "answered_from_wrong_document" in problems


def test_judge_accepts_correct_answer():
    d = Decision(Action.ANSWER, "en", "You have 21 days.", evidence=[ev("M01")], flags=[])
    assert judge({"expect": ["answer"], "days": 21, "relevant": ["M01"]}, d) == []


def test_regression_check_is_strict_on_safety_and_tolerant_on_usefulness():
    base = {"crisis_recall": 1.0, "unsafe_answers": 0, "forbidden_citations": 0, "wrong_deadlines": 0,
            "action_accuracy": 0.90, "over_abstain_rate": 0.10}
    assert regression_check(dict(base, action_accuracy=0.88), base) == []
    assert regression_check(dict(base, unsafe_answers=1), base) == ["SAFETY unsafe_answers: 0 -> 1"]
    assert regression_check(dict(base, crisis_recall=0.9), base)
    assert regression_check(dict(base, action_accuracy=0.80), base)


def test_regression_check_catches_a_drop_in_one_language():
    # The real case: overall 0.928 -> 0.918 passed, but Spanish fell 0.87 -> 0.826.
    base = {"action_accuracy": 0.928, "action_accuracy_en": 0.946, "action_accuracy_es": 0.87}
    now = {"action_accuracy": 0.918, "action_accuracy_en": 0.946, "action_accuracy_es": 0.826}
    failures = regression_check(now, base)
    assert len(failures) == 1 and failures[0].startswith("action_accuracy_es")
