
import re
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
        for term in ("calculate", "duration", "difference", "total", "average", "sum")
    ):
        plan.append(
            "Check whether a calculation is required and use only document-provided values."
        )

    if any(term in q for term in ("table", "tabular", "rows", "columns", "policy")):
        plan.append(
            "Inspect relevant tables and page text; preserve row/column relationships."
        )

    if any(term in q for term in ("excel", "xlsx", "spreadsheet", "save")):
        plan.append(
            "Prepare only the specifically requested output for export, if export is requested."
        )

    plan.extend(
        [
            "Check that evidence matches the requested person/document and supports the answer.",
            "Return a grounded answer and disclose missing evidence instead of guessing.",
        ]
    )

    return plan


def review_final_answer(
    answer: str,
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Classify answer outcomes using conservative, rule-based checks.

    This function does not independently prove factual correctness.
    """

    answer_text = str(answer or "").strip()
    answer_lower = answer_text.lower()

    valid_evidence = (
        [item for item in evidence if isinstance(item, dict)]
        if isinstance(evidence, list)
        else []
    )

    def evidence_content(item: dict[str, Any]) -> str:
        """Collect readable text from supported evidence fields."""

        parts = []

        for key in ("content", "text", "page_text", "evidence"):
            value = item.get(key)

            if isinstance(value, str):
                parts.append(value)

        return " ".join(parts)

    evidence_texts = [
        evidence_content(item).lower()
        for item in valid_evidence
    ]

    failure_markers = (
        "could not complete the document search",
        "language model request failed",
        "could not process the question",
        "could not generate the final answer",
    )

    not_found_markers = (
        "could not be found in the uploaded documents",
        "could not be found in the supplied document evidence",
        "could not find the requested information",
        "not found in the uploaded documents",
        "information could not be found",
        "insufficient evidence",
    )

    explicit_markers = (
        "not listed",
        "not specified",
        "not provided",
        "not available",
    )

    # Map requested fields to common document label variants.
    field_aliases = {
        "blood group": ("blood group", "blood type"),
        "nationality": ("nationality", "nationalities"),
        "date of birth": ("date of birth", "dob", "birth date"),
        "passport number": ("passport number", "passport no"),
        "aadhaar number": ("aadhaar number", "aadhar number"),
    }

    requested_field = next(
        (
            field
            for field, aliases in field_aliases.items()
            if any(alias in answer_lower for alias in aliases)
        ),
        None,
    )

    requested_aliases = (
        field_aliases[requested_field]
        if requested_field
        else ()
    )

    # Evidence must mention the requested field before it can support
    # a field-specific "not listed" classification.
    field_evidence = [
        text
        for text in evidence_texts
        if requested_aliases
        and any(alias in text for alias in requested_aliases)
    ]

    # Extract a person named in possessive form, e.g. Rahul Sharma's.
    answer_name_match = re.search(
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})['’]s\b",
        answer_text,
    )

    answer_person = (
        answer_name_match.group(1).strip().lower()
        if answer_name_match
        else None
    )

    # Recognize explicit identity fields such as "Name: Rahul Sharma".
    identity_pattern = re.compile(
        r"(?im)^\s*(?:name|employee name|document holder|full name)"
        r"\s*:\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\s*$"
    )

    evidence_people = set()

    for item in valid_evidence:
        text = evidence_content(item)

        evidence_people.update(
            name.strip().lower()
            for name in identity_pattern.findall(text)
        )

        # Also recognize lines such as:
        # Amit Patil - Nationality: Indian
        # Rahul Sharma — Blood Group: Not listed
        for line in text.splitlines():
            match = re.match(
                r"^\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})"
                r"\s*[-–—]\s*(?:nationality|blood group|blood type|"
                r"date of birth|passport number|aadhaar number)\s*:",
                line.strip(),
                re.IGNORECASE,
            )

            if match:
                evidence_people.add(
                    match.group(1).strip().lower()
                )

    identity_conflict = bool(
        answer_person
        and evidence_people
        and answer_person not in evidence_people
    )

    # Determine the outcome conservatively.
    if not answer_text:
        status = "needs_review"
        reason = "The agent produced an empty answer."

    elif any(marker in answer_lower for marker in failure_markers):
        status = "needs_review"
        reason = "The agent reported a processing or model failure."

    elif identity_conflict:
        status = "needs_review"
        reason = (
            "The evidence appears to identify a different person "
            "from the answer. Verify identity before accepting the answer."
        )

    elif any(marker in answer_lower for marker in explicit_markers):
        explicit_evidence = any(
            any(marker in text for marker in explicit_markers)
            for text in field_evidence
        )

        if explicit_evidence:
            status = "explicitly_not_listed"
            reason = (
                "Evidence for the requested field explicitly indicates "
                "that its value is unavailable or unlisted."
            )
        else:
            status = "needs_review"
            reason = (
                "The evidence does not establish that the requested "
                "field is explicitly unlisted."
            )

    elif any(marker in answer_lower for marker in not_found_markers):
        if not valid_evidence:
            status = "insufficient_evidence"
            reason = (
                "The answer indicates the requested information was not "
                "established, and no supporting evidence was attached."
            )
        else:
            status = "not_found"
            reason = (
                "The answer states that the requested information was not found."
            )

    elif not valid_evidence:
        status = "needs_review"
        reason = "The answer has no attached evidence."

    elif requested_field and not field_evidence:
        status = "needs_review"
        reason = (
            "The attached evidence does not mention the requested field."
        )

    else:
        status = "evidence_attached_review_required"
        reason = (
            "Potentially relevant evidence is attached, but the answer's "
            "value and person-field association are not fully verified."
        )

    return {
        "status": status,
        "reason": reason,
        "evidence_count": len(valid_evidence),
        "reviewed": True,
        "verification_limit": (
             "Heuristic field and name checks only; not a semantic fact-check. "
             "This function does not prove factual entailment or resolve "
             "ambiguous identity evidence."
        ),
    }

# =========================================================
# MULTI-AGENT WORKFLOW: SUPERVISOR + VERIFICATION CONTRACT
# =========================================================

from typing import Any


def supervisor_route(question: str) -> dict[str, Any]:
    """
    Initial supervisor router.

    Selects the workflow and required roles from the question.
    This is a deterministic routing scaffold, not an LLM decision.
    Existing retrieval tools remain responsible for document search.
    """
    q = str(question or "").strip().lower()

    if not q:
        return {
            "task_type": "invalid",
            "agents": [],
            "reason": "The question is empty.",
        }

    calculation_terms = (
        "calculate", "total", "sum", "average",
        "difference", "how many", "maximum", "minimum",
    )
    comparison_terms = (
        "compare", "comparison", "highest", "lowest",
        "rank", "ranking", "versus",
    )
    export_terms = (
        "export to excel", "save to excel",
        "download excel", "spreadsheet",
    )

    if any(term in q for term in export_terms):
        task_type = "export"
    elif any(term in q for term in comparison_terms):
        task_type = "comparison"
    elif any(term in q for term in calculation_terms):
        task_type = "calculation"
    else:
        task_type = "document_question"

    agents = ["supervisor", "information"]

    if task_type in {"calculation", "comparison", "export"}:
        agents.append("task_executor")

    agents.extend(["verification", "response"])

    return {
        "task_type": task_type,
        "agents": agents,
        "reason": (
            "Selected workflow from detected question intent. "
            "The selected roles still need to be executed by the workflow."
        ),
    }


def verify_evidence_contract(
    question: str,
    evidence: list[dict[str, Any]],
    answer: str = "",
) -> dict[str, Any]:
    """Verify that an answer matches structured or text-based document evidence."""
    import re
    from collections import defaultdict

    valid_items = (
        [item for item in evidence if isinstance(item, dict)]
        if isinstance(evidence, list)
        else []
    )

    def normalize(value: Any) -> str:
        text = str(value or "").replace("\u202f", " ").replace("\u00a0", " ")
        text = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
        return re.sub(r"\s+", " ", text).strip()

    def canonical_field(value: Any) -> str | None:
        field = normalize(value).replace(" ", "_")
        aliases = {
            "nationality": {"nationality", "citizenship", "citizen"},
            "employee_id": {
                "employee_id", "employee_number", "staff_id",
                "staff_number", "employee_identification_number",
            },
            "date_of_birth": {
                "date_of_birth", "dob", "birth_date", "birthdate",
            },
            "passport_number": {
                "passport_number", "passport_no", "passport_id",
                "document_number", "document_no", "document_id",
            },
            "name": {
                "name", "full_name", "employee_name", "holder_name",
                "document_holder", "document_holder_name",
            },
        }
        for canonical, names in aliases.items():
            if field in names:
                return canonical
        return None

    field_patterns = [
        ("name", r"\b(?:full\s+name|holder'?s\s+name|"
                 r"document\s+holder'?s\s+name|employee\s+name|name)\b"),
        ("date_of_birth", r"\b(?:date\s+of\s+birth|birth\s+date|birthdate|dob)\b"),
        ("employee_id", r"\b(?:employee\s+id|employee\s+number|staff\s+id|staff\s+number)\b"),
        ("passport_number", r"\b(?:passport\s+number|passport\s+no\.?|passport\s+id)\b"),
        ("nationality", r"\b(?:nationality|citizenship)\b"),
    ]

    field_phrases = {
        "name": r"(?:document\s+holder'?s\s+name|holder'?s\s+name|full\s+name|employee\s+name|name)",
        "date_of_birth": r"(?:date\s+of\s+birth|birth\s+date|birthdate|dob)",
        "employee_id": r"(?:employee\s+id|employee\s+number|staff\s+id|staff\s+number)",
        "passport_number": r"(?:passport\s+number|passport\s+no\.?|passport\s+id)",
        "nationality": r"(?:nationality|citizenship)",
    }

    q = str(question or "").strip()
    clean_answer = str(answer or "")
    clean_answer = clean_answer.replace("\u202f", " ")
    clean_answer = clean_answer.replace("\u00a0", " ")
    clean_answer = re.sub(r"【[^】]*】", " ", clean_answer)
    clean_answer = re.sub(r"[*_`]", "", clean_answer)
    clean_answer = re.sub(r"\s+", " ", clean_answer).strip()

    requested_field = next(
        (
            field for field, pattern in field_patterns
            if re.search(pattern, q, re.I)
        ),
        None,
    )

    if not requested_field:
        return {
            "status": "requires_review",
            "reason": "This field type is not yet supported by the verifier.",
            "evidence_count": len(valid_items),
            "verified_fact": False,
        }

    # Identify a person only when the question actually names one.
    person_match = re.search(
        r"\bwhat\s+is\s+(.+?)\s*(?:['’]s)\s+"
        + field_phrases[requested_field] + r"\b",
        q,
        re.I,
    )

    if not person_match:
        person_match = re.search(
            r"\bwhat\s+is\s+(.+?)\s+"
            + field_phrases[requested_field] + r"\b",
            q,
            re.I,
        )

    generic_subjects = {
    "the",
    "this document",
    "the document",
    "document holder",
    "the document holder",
    "holder",
    "the holder",
    "this person",
}

    requested_person = ""
    if person_match:
        candidate = normalize(person_match.group(1))
        if candidate and candidate not in generic_subjects:
            requested_person = candidate

    # Extract the answer value for the requested field.
    answer_patterns = {
        "name": (
            r"(?:document\s+holder'?s\s+name|holder'?s\s+name|"
            r"full\s+name|employee\s+name|name)"
            r"\s*(?:is|:)\s*(.+?)\s*$"
        ),
        "nationality": (
            r"\b(?:nationality|citizenship)\s*(?:is|:)\s*"
            r"([A-Za-z]+)\b"
        ),
        "employee_id": (
            r"(?:employee\s+id|employee\s+number|staff\s+id|staff\s+number)"
            r"\s*(?:is|:)\s*([A-Z0-9][A-Z0-9/-]*)"
        ),
        "date_of_birth": (
            r"(?:date\s+of\s+birth|birth\s+date|birthdate|dob)"
            r"\s*(?:is|:)\s*"
            r"(\d{1,2}\s+[A-Za-z]+\s+\d{4}|"
            r"[A-Za-z]+\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2})"
        ),
        "passport_number": (
            r"(?:passport\s+number|passport\s+no\.?|passport\s+id)"
            r"\s*(?:is|:)\s*([A-Z0-9]{5,12})\b"
        ),
    }

    if requested_field == "passport_number" and re.search(
        r"\*{2,}|[xX]{3,}", clean_answer
    ):
        return {
            "status": "requires_review",
            "reason": (
                "The passport number is masked in the supplied answer. "
                "Verify the original unmasked value before masking the response."
            ),
            "requested_person": requested_person,
            "requested_field": requested_field,
            "evidence_count": len(valid_items),
            "verified_fact": False,
        }

    answer_match = re.search(
        answer_patterns[requested_field],
        clean_answer,
        re.I,
    )

    if not answer_match:
        return {
            "status": "requires_review",
            "reason": "Could not reliably extract the answer's field value.",
            "requested_person": requested_person,
            "requested_field": requested_field,
            "evidence_count": len(valid_items),
            "verified_fact": False,
        }

    answer_value = normalize(answer_match.group(1))

    if not answer_value:
        return {
            "status": "requires_review",
            "reason": "The extracted answer value is empty.",
            "requested_person": requested_person,
            "requested_field": requested_field,
            "evidence_count": len(valid_items),
            "verified_fact": False,
        }

    if answer_value in {
        "not listed", "not specified", "unknown",
        "not available", "none", "n a",
    }:
        return {
            "status": "requires_review",
            "reason": "An unavailable or placeholder value cannot verify a fact.",
            "requested_person": requested_person,
            "requested_field": requested_field,
            "evidence_count": len(valid_items),
            "verified_fact": False,
        }

    label_patterns = {
        "name": (
            r"(?:document\s+holder'?s\s+name|holder'?s\s+name|"
            r"employee\s+name|full\s+name|name)"
        ),
        "nationality": r"(?:nationality|citizenship)",
        "employee_id": (
            r"(?:employee\s+id|employee\s+number|staff\s+id|staff\s+number)"
        ),
        "date_of_birth": r"(?:date\s+of\s+birth|birth\s+date|birthdate|dob)",
        "passport_number": (
            r"(?:passport\s+number|passport\s+no\.?|passport\s+id|"
            r"document\s+number|document\s+no\.?)"
        ),
    }

    def extract_labeled_value(
        text: str,
        label_pattern: str,
    ) -> str | None:
        """Extract a value from a labeled line or a label/value pair."""
        lines = [
            re.sub(r"\s+", " ", line.replace("\u00a0", " ")).strip()
            for line in text.splitlines()
        ]

        for index, line in enumerate(lines):
            if not line:
                continue

            match = re.match(
                r"^\s*" + label_pattern + r"\s*(?::\s*|\s+)(.+?)\s*$",
                line,
                re.I,
            )
            if match:
                value = match.group(1).strip(" :-")
                if normalize(value) not in {
                    "", "field", "value", "not listed",
                    "unknown", "not available", "n a", "none",
                }:
                    return value

            if re.fullmatch(label_pattern, line, re.I):
                for next_line in lines[index + 1:]:
                    if not next_line:
                        continue
                    if re.fullmatch(
                        r"(?:field|value|document type)",
                        next_line,
                        re.I,
                    ):
                        continue
                    return next_line

        return None

    supported_values = defaultdict(list)

    for item in valid_items:
        raw_field = canonical_field(item.get("field"))
        raw_value = str(item.get("value") or "").strip()
        matched_person = normalize(item.get("matched_person"))

        # Structured evidence is preferred.
        if raw_field == requested_field and raw_value:
            if requested_person and matched_person != requested_person:
                # Do not accept another person's structured field.
                pass
            else:
                value_key = normalize(raw_value)
                if value_key not in {
                    "not listed", "not specified", "unknown",
                    "not available", "n a", "none",
                }:
                    supported_values[value_key].append({
                        "document": item.get("document"),
                        "page": item.get("page"),
                    })
                    continue

        text_parts = [
            item[key]
            for key in ("content", "text", "page_text", "evidence")
            if isinstance(item.get(key), str)
        ]
        text = "\n".join(text_parts)

        if not text:
            continue

        # If a person was named in the question, require identity evidence.
        if requested_person:
            identity_value = (
                item.get("matched_person")
                or extract_labeled_value(
                    text,
                    r"(?:document\s+holder'?s\s+name|"
                    r"employee\s+name|full\s+name|name)",
                )
            )
            if normalize(identity_value) != requested_person:
                continue

        field_value = extract_labeled_value(
            text,
            label_patterns[requested_field],
        )

        # Passport OCR can put English labels after Hindi text
        # and separate the given names from the surname.
        if requested_field == "name" and not field_value:
            lines = [
                re.sub(r"\s+", " ", line).strip()
                for line in text.splitlines()
            ]

            surname = None
            given_names = None

            for index, line in enumerate(lines):
                if re.search(r"/\s*Surname\s*$", line, re.I):
                    for candidate in lines[index + 1:]:
                        if candidate.strip():
                            surname = candidate.strip()
                            break

                if re.search(
                    r"/\s*Given\s+Names?\s*(?:\(s\))?\s*$",
                    line,
                    re.I,
                ):
                    for candidate in lines[index + 1:]:
                        if candidate.strip():
                            given_names = candidate.strip()
                            break

            if surname and given_names:
                field_value = f"{given_names} {surname}"

        if not field_value:
            continue

        value_key = normalize(field_value)
        if value_key in {
            "not listed", "not specified", "unknown",
            "not available", "n a", "none",
        }:
            continue

        supported_values[value_key].append({
            "document": item.get("document"),
            "page": item.get("page"),
        })

    if not supported_values:
        return {
            "status": "insufficient_evidence",
            "reason": (
                "No evidence item supports the requested field for the "
                "requested person, or no matching field value was found."
            ),
            "requested_person": requested_person,
            "requested_field": requested_field,
            "evidence_count": len(valid_items),
            "verified_fact": False,
        }

    if len(supported_values) > 1:
        return {
            "status": "conflicting_evidence",
            "reason": "Matching evidence gives different values for this field.",
            "requested_person": requested_person,
            "requested_field": requested_field,
            "candidate_values": sorted(supported_values.keys()),
            "evidence_count": len(valid_items),
            "verified_fact": False,
        }

    verified_value = next(iter(supported_values))

    if verified_value != answer_value:
        return {
            "status": "answer_mismatch",
            "reason": "The answer does not match the value in matching evidence.",
            "requested_person": requested_person,
            "requested_field": requested_field,
            "answer_value": answer_value,
            "evidence_value": verified_value,
            "evidence_count": len(valid_items),
            "verified_fact": False,
        }

    return {
        "status": "supported",
        "reason": (
            "Matching evidence supports the requested field and answer value. "
            "For generic questions, multiple distinct values are treated as "
            "conflicting evidence."
        ),
        "requested_person": requested_person,
        "requested_field": requested_field,
        "verified_value": verified_value,
        "matching_evidence_items": len(supported_values[verified_value]),
        "evidence_count": len(valid_items),
        "verified_fact": True,
    }

def reconcile_review_with_evidence_contract(
    review: dict[str, Any],
    evidence_contract: dict[str, Any],
) -> dict[str, Any]:
    """Make review status consistent with the evidence-contract outcome."""

    result = dict(review or {})
    contract_status = (evidence_contract or {}).get(
        "status", "requires_review"
    )

    result["evidence_contract_status"] = contract_status

    status_mapping = {
        "supported": "evidence_contract_supported",
        "conflicting_evidence": "conflicting_evidence",
        "answer_mismatch": "answer_mismatch",
        "insufficient_evidence": "insufficient_evidence",
        "requires_review": "evidence_attached_review_required",
    }

    if contract_status in status_mapping:
        result["status"] = status_mapping[contract_status]

    if contract_status == "supported":
        result["reason"] = (
            "The implemented evidence checks passed for this question. "
            "This does not establish general semantic correctness or "
            "document authenticity."
        )
    elif contract_status == "conflicting_evidence":
        result["reason"] = (
            "Matching evidence contains conflicting values; the answer "
            "must not be treated as verified."
        )
    elif contract_status == "answer_mismatch":
        result["reason"] = (
            "The generated answer differs from the value supported "
            "by the evidence contract."
        )
    elif contract_status == "insufficient_evidence":
        result["reason"] = (
            "The available evidence did not satisfy the evidence contract."
        )

    result["verified_fact"] = (
        contract_status == "supported"
        and evidence_contract.get("verified_fact") is True
    )

    return result