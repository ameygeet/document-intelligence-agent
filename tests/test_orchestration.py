
from agent.orchestration import (
    build_question_plan,
    review_final_answer,
)


def test_question_plan_always_checks_evidence():
    plan = build_question_plan("What is the employee's nationality?")

    assert any("evidence" in step.lower() for step in plan)
    assert any("grounded answer" in step.lower() for step in plan)


def test_question_plan_detects_table_question():
    plan = build_question_plan("Summarize the policy table")

    assert any("tables" in step.lower() for step in plan)


def test_question_plan_detects_excel_request():
    plan = build_question_plan("Export the results to Excel")

    assert any("export" in step.lower() for step in plan)


def test_empty_answer_needs_review():
    result = review_final_answer("", [])

    assert result["status"] == "needs_review"
    assert result["reviewed"] is True


def test_missing_information_is_flagged():
    result = review_final_answer(
        "The nationality could not be found in the uploaded documents.",
        [],
    )

    assert result["status"] == "insufficient_evidence"


def test_evidence_does_not_claim_semantic_verification():
    result = review_final_answer(
        "The employee is Indian.",
        [{"text": "Nationality: Indian"}],
    )

    assert result["status"] == "evidence_attached_review_required"
    assert "not a semantic fact-check" in result["verification_limit"]
