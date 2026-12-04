
from typing import Any


def build_question_plan(question: str) -> list[str]:
    """Create an explicit, inspectable plan from the user's request."""
    q = str(question or "").lower()
    plan = [
        "Identify the requested facts or deliverables.",
        "Retrieve relevant evidence from uploaded documents.",
    ]

    if any(
        term in q
        for term in (
            "calculate", "duration", "difference",
            "total", "average", "sum",
        )
    ):
        plan.append(
            "Check whether a calculation is required and use only "
            "document-provided values."
        )

    if any(
        term in q
        for term in ("table", "tabular", "rows", "columns", "policy")
    ):
        plan.append(
            "Inspect relevant tables and page text; preserve "
            "row/column relationships."
        )

    if any(
        term in q
        for term in ("excel", "xlsx", "spreadsheet", "save")
    ):
        plan.append(
            "Prepare only the specifically requested output for export, "
            "if export is requested."
        )

    plan.extend([
        "Check that evidence matches the requested person/document "
        "and supports the answer.",
        "Return a grounded answer and disclose missing evidence "
        "instead of guessing.",
    ])

    return plan


def review_final_answer(
    answer: str,
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """Perform a conservative evidence-presence review (not an LLM truth proof)."""
    answer_text = str(answer or "").strip()
    evidence_count = len(evidence) if isinstance(evidence, list) else 0

    missing_markers = (
        "could not be found",
        "could not find",
        "not found in the uploaded",
        "insufficient evidence",
        "could not complete",
        "language model request failed",
    )

    is_missing = any(
        marker in answer_text.lower()
        for marker in missing_markers
    )

    if not answer_text:
        status = "needs_review"
        reason = "The agent produced an empty answer."
    elif evidence_count == 0 and not is_missing:
        status = "needs_review"
        reason = (
            "The answer has no attached evidence; "
            "verify before relying on it."
        )
    elif is_missing:
        status = "insufficient_evidence"
        reason = (
            "The answer indicates the requested information "
            "was not established."
        )
    else:
        status = "evidence_attached_review_required"
        reason = (
            "Evidence was attached, but this lightweight check "
            "does not prove every claim is supported."
        )

    return {
        "status": status,
        "reason": reason,
        "evidence_count": evidence_count,
        "reviewed": True,
        "verification_limit": (
            "Presence-based check only; not a semantic fact-check."
        ),
    }
