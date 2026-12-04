from pathlib import Path
from typing import Any
from datetime import datetime
import pandas as pd
import json
import os
import re
from difflib import SequenceMatcher

from dotenv import load_dotenv
from groq import Groq, BadRequestError, RateLimitError

from agent.document_agent import get_processed_documents
from agent.retrieval import hybrid_search
from agent.reranker import rerank_results
from agent.orchestration import (
    build_question_plan,
    review_final_answer,
    supervisor_route,
    verify_evidence_contract,
    reconcile_review_with_evidence_contract,
)

# =========================================================
# ENVIRONMENT VARIABLES
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"

load_dotenv(ENV_FILE)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise RuntimeError(
        f"GROQ_API_KEY was not found.\n"
        f"Expected .env file at: {ENV_FILE}"
    )


# =========================================================
# GROQ CLIENT
# =========================================================

client = Groq(
    api_key=GROQ_API_KEY
)

# =========================================================
# MODEL CONFIGURATION
# =========================================================

# Agent reasoning and tool selection
MODEL_NAME = os.getenv(
    "GROQ_AGENT_MODEL",
    "openai/gpt-oss-20b",
)

# Final grounded answer
FINAL_MODEL_NAME = os.getenv(
    "GROQ_FINAL_MODEL",
    "openai/gpt-oss-120b",
)

# =========================================================
# TOOL 1 — TEXT SEARCH
# =========================================================

def search_text(
    query: str,
    document_name: str | None = None
) -> list[dict[str, Any]]:
    """
    Search normal document text using:

    1. BM25
    2. Vector search
    3. CrossEncoder reranking
    """

    if not query or not query.strip():
        return []

    try:
        candidates = hybrid_search(
            query=query,
            document_name=document_name,
            top_k=15,
        )

        if not candidates:
            return []

        reranked_results = rerank_results(
            query=query,
            results=candidates,
            top_k=10,
        )

        return reranked_results[:5]

    except Exception as exc:
        print(
            f"Hybrid retrieval/reranking failed: {exc}"
        )
        return []

# =========================================================
# TOOL 2 — TABLE SEARCH
# =========================================================

def search_tables(
    query: str,
    document_name: str | None = None
) -> list[dict[str, Any]]:
    """
    Document-driven table search.

    This function does NOT contain hard-coded:
    - food names
    - restaurant names
    - product names
    - employee names
    - dataset-specific values

    It discovers table rows and columns directly from
    the processed documents.
    """

    if not query or not query.strip():
        return []

    documents = get_processed_documents()

    if not isinstance(documents, list):
        return []

    # =========================================================
    # NORMALIZATION
    # =========================================================

    def normalize_text(value: Any) -> str:
        if value is None:
            return ""

        text = str(value).lower()

        text = (
            text
            .replace("®", "")
            .replace("™", "")
            .replace("’", "'")
            .replace("–", "-")
            .replace("—", "-")
            .replace("/", " ")
        )

        text = re.sub(
            r"[^a-z0-9\s-]",
            " ",
            text
        )

        text = re.sub(
            r"\s+",
            " ",
            text
        ).strip()

        return text

    normalized_query = normalize_text(query)

    # =========================================================
    # REQUESTED FIELDS
    #
    # These are generic table concepts, not dataset items.
    # =========================================================

    field_mapping = {
        "calories": [
            "calories",
            "calorie",
            "kcal",
        ],
        "total_fat": [
            "total fat",
            "fat",
        ],
        "sodium": [
            "sodium",
        ],
        "protein": [
            "protein",
        ],
        "sat_fat": [
            "sat fat",
            "saturated fat",
        ],
        "trans_fat": [
            "trans fat",
        ],
        "cholesterol": [
            "cholesterol",
        ],
        "total_carb": [
            "total carb",
            "total carbs",
            "carbohydrate",
            "carbohydrates",
            "carbs",
        ],
        "fiber": [
            "fiber",
        ],
        "sugar": [
            "sugar",
        ],
    }

    requested_fields = []

    for field, keywords in field_mapping.items():

        if any(
            normalize_text(keyword) in normalized_query
            for keyword in keywords
        ):
            requested_fields.append(field)

    # =========================================================
    # STEP 1
    # EXTRACT ALL TABLE ROWS FROM THE DOCUMENT
    #
    # No hard-coded item names.
    # =========================================================

    all_rows: list[dict[str, Any]] = []

    for document in documents:

        if not isinstance(document, dict):
            continue

        current_document = document.get(
            "document"
        )

        if (
            document_name
            and current_document != document_name
        ):
            continue

        evidence_list = document.get(
            "evidence",
            []
        )

        if not isinstance(evidence_list, list):
            continue

        for evidence in evidence_list:

            if not isinstance(evidence, dict):
                continue

            if evidence.get(
                "content_type"
            ) != "table":
                continue

            table = evidence.get(
                "content"
            )

            # -------------------------------------------------
            # Stored table may be JSON string
            # -------------------------------------------------

            if isinstance(table, str):

                try:
                    table = json.loads(table)

                except Exception:

                    try:
                        import ast

                        table = ast.literal_eval(
                            table
                        )

                    except Exception:
                        continue

            if not isinstance(table, list):
                continue

            if len(table) < 2:
                continue

            # -------------------------------------------------
            # HEADER
            # -------------------------------------------------

            header = table[0]

            if not isinstance(header, list):
                continue

            headers = []

            for column in header:

                if column is None:
                    headers.append("")

                else:
                    headers.append(
                        normalize_text(column)
                    )

            # -------------------------------------------------
            # ROWS
            # -------------------------------------------------

            for row in table[1:]:

                if not isinstance(row, list):
                    continue

                row_data = {}

                for index, value in enumerate(row):

                    if index >= len(headers):
                        continue

                    column_name = headers[index]

                    if not column_name:
                        continue

                    if value is None:
                        value = ""

                    row_data[column_name] = (
                        str(value).strip()
                    )

                if not row_data:
                    continue

                # -------------------------------------------------
                # Generic identifiers
                # -------------------------------------------------

                item = row_data.get(
                    "item",
                    ""
                )

                restaurant = row_data.get(
                    "restaurant",
                    ""
                )

                # Some datasets won't have "item".
                # Discover possible identifying columns.
                identifier_candidates = [
                    "item",
                    "product",
                    "product name",
                    "name",
                    "employee",
                    "employee name",
                    "customer",
                    "customer name",
                    "company",
                    "organization",
                    "description",
                    "title",
                    "month",
                    "category",
                    "type",
                    "date",
                    "period",
                ]

                identifiers = []

                for key in identifier_candidates:

                    value = row_data.get(key)

                    if value:
                        identifiers.append(
                            str(value).strip()
                        )

                all_rows.append(
                    {
                        "document": current_document,
                        "page": evidence.get("page"),
                        "row_data": row_data,
                        "item": item,
                        "restaurant": restaurant,
                        "identifiers": identifiers,
                    }
                )

    # =========================================================
    # NO TABLES
    # =========================================================

    if not all_rows:
        return []

    # =========================================================
    # STEP 2
    # DISCOVER IDENTIFIABLE VALUES FROM THE DOCUMENT
    #
    # This is where the system becomes document-driven.
    # =========================================================

    document_entities: list[dict[str, Any]] = []

    seen_entities = set()

    for row in all_rows:

        for identifier in row.get(
            "identifiers",
            []
        ):

            normalized_identifier = normalize_text(
                identifier
            )

            if not normalized_identifier:
                continue

            key = (
                row.get("document"),
                normalized_identifier,
            )

            if key in seen_entities:
                continue

            seen_entities.add(key)

            document_entities.append(
                {
                    "value": identifier,
                    "normalized": normalized_identifier,
                    "document": row.get(
                        "document"
                    ),
                }
            )

    # =========================================================
    # STEP 3
    # FIND ENTITIES EXPLICITLY MENTIONED IN QUESTION
    #
    # Example:
    #
    # "Compare Big Mac and McChicken"
    #
    # If those values exist in the document, they are
    # discovered dynamically.
    # =========================================================

    matched_entities = []

    for entity in document_entities:

        entity_name = entity.get(
            "normalized",
            ""
        )

        if not entity_name:
            continue

        if entity_name in normalized_query:

            matched_entities.append(
                entity
            )

    # =========================================================
    # LONGEST MATCH FIRST
    #
    # Prevent:
    #
    # "Chicken"
    #
    # from being preferred over:
    #
    # "Grilled Chicken Sandwich"
    # =========================================================

    matched_entities.sort(
        key=lambda entity: len(
            entity.get(
                "normalized",
                ""
            )
        ),
        reverse=True,
    )

    # Remove nested/duplicate matches.
    selected_entities = []

    for entity in matched_entities:

        entity_text = entity.get(
            "normalized",
            ""
        )

        already_covered = False

        for selected in selected_entities:

            selected_text = selected.get(
                "normalized",
                ""
            )

            if (
                entity_text != selected_text
                and entity_text in selected_text
            ):
                already_covered = True
                break

        if not already_covered:
            selected_entities.append(
                entity
            )

    # =========================================================
    # STEP 4
    # RETURN ONLY ROWS MATCHING EXPLICIT ENTITIES
    # =========================================================

    matched_rows = []

    if selected_entities:

        selected_entity_names = {
            entity.get(
                "normalized",
                ""
            )
            for entity in selected_entities
        }

        for row in all_rows:

            row_identifiers = [
                normalize_text(value)
                for value in row.get(
                    "identifiers",
                    []
                )
            ]

            if not any(
                identifier in selected_entity_names
                for identifier in row_identifiers
            ):
                continue

            row_data = row.get(
                "row_data",
                {}
            )

            data = {}

            # -------------------------------------------------
            # Return only requested fields
            # -------------------------------------------------

            if requested_fields:

                for field in requested_fields:

                    if field in row_data:

                        data[field] = row_data[
                            field
                        ]

            else:

                data = {
                    key: value
                    for key, value
                    in row_data.items()
                    if value != ""
                }

            if not data:
                continue

            matched_rows.append(
                {
                    "document": row.get(
                        "document"
                    ),
                    "page": row.get(
                        "page"
                    ),
                    "content_type": "table_row",
                    "item": row.get(
                        "item",
                        ""
                    ),
                    "restaurant": row.get(
                        "restaurant",
                        ""
                    ),
                    "data": data,
                }
            )

    # =========================================================
    # STEP 5
    # REMOVE DUPLICATES
    # =========================================================

    unique_results = []

    seen_results = set()

    for result in matched_rows:

        key = (
            result.get("document"),
            result.get("page"),
            normalize_text(
                result.get(
                    "item",
                    ""
                )
            ),
            normalize_text(
                result.get(
                    "restaurant",
                    ""
                )
            ),
            json.dumps(
                result.get(
                    "data",
                    {}
                ),
                sort_keys=True,
            ),
        )

        if key in seen_results:
            continue

        seen_results.add(key)

        unique_results.append(
            result
        )

    # =========================================================
    # STEP 6
    # NO EXPLICIT ENTITY
    #
    # For vague questions such as:
    #
    # "What are the calories in a different food item?"
    #
    # DO NOT return random table rows.
    # =========================================================

    if not selected_entities:
        return []

    return unique_results

# =========================================================
# TOOL 3 — OCR SEARCH
# =========================================================

def search_ocr(
    query: str,
    document_name: str | None = None
) -> list[dict[str, Any]]:
    """
    Search OCR-derived evidence.

    OCR evidence is stored during document ingestion.
    """

    if not query or not query.strip():
        return []

    documents = get_processed_documents()

    query_words = [
        word.lower()
        for word in re.findall(
            r"\b[a-zA-Z0-9]+\b",
            query
        )
        if len(word) > 2
    ]

    results = []

    for document in documents:

        if not isinstance(document, dict):
            continue

        current_document = document.get(
            "document"
        )

        if (
            document_name
            and current_document != document_name
        ):
            continue

        evidence_list = document.get(
            "evidence",
            []
        )

        if not isinstance(evidence_list, list):
            continue

        for evidence in evidence_list:

            if not isinstance(evidence, dict):
                continue

            content_type = evidence.get(
                "content_type"
            )

            source = str(
                evidence.get(
                    "source",
                    ""
                )
            ).lower()

            # Accept OCR evidence using either the
            # content_type or source field.
            if (
                content_type != "ocr"
                and "ocr" not in source
            ):
                continue

            content = evidence.get(
                "content",
                ""
            )

            if not content:
                continue

            content_text = str(
                content
            )

            content_lower = content_text.lower()

            # -------------------------------------------------
            # Score OCR evidence by query word overlap
            # -------------------------------------------------

            score = 0

            for word in query_words:

                if word in content_lower:
                    score += 1

            if query_words and score == 0:
                continue

            results.append(
                {
                    "document": current_document,
                    "page": evidence.get(
                        "page"
                    ),
                    "content_type": "ocr",
                    "content": content_text[:2500],
                    "source": evidence.get(
                        "source",
                        "ocr"
                    ),
                    "score": score,
                }
            )

    results.sort(
        key=lambda item: item.get(
            "score",
            0
        ),
        reverse=True,
    )

    return results[:8]


# =========================================================
# TOOL 4 — STRUCTURED FIELD SEARCH
# =========================================================

def search_structured_fields(
    query: str,
    document_name: str | None = None
) -> list[dict[str, Any]]:
    """
    Search explicitly extracted structured fields.

    Supports:
    - nationality
    - citizenship
    - name
    - date of birth
    - document number
    - passport number
    - gender
    - nationality code

    If the query contains a person's name, only evidence
    belonging to that person is returned.
    """

    if not query or not query.strip():
        return []

    documents = get_processed_documents()

    print("\n=== DOCUMENT STORE DEBUG ===")

    for doc in documents:
        if isinstance(doc, dict):
            print(
                "Document:",
                doc.get("document"),
                "| Evidence records:",
                len(doc.get("evidence", []))
            )

    print("Requested document:", document_name)
    print("Search query:", query)

    print("=== END DOCUMENT STORE DEBUG ===\n")

    print("\n=== NIKHIL PASSPORT EVIDENCE DEBUG ===")

    for doc in documents:
        if not isinstance(doc, dict):
            continue

        doc_name = str(doc.get("document", ""))

        if "nikhil" not in doc_name.lower():
            continue

        print("Passport document:", repr(doc_name))

        for item in doc.get("evidence", []):
            if not isinstance(item, dict):
                continue

            print({
                "page": item.get("page"),
                "content_type": item.get("content_type"),
                "field": item.get("field"),
                "value": item.get("value"),
                "content": str(
                    item.get("content", item.get("text", ""))
                )[:300],
            })

    print("=== END NIKHIL PASSPORT EVIDENCE DEBUG ===\n")

    query_text = str(query).strip()
    query_lower = query_text.lower()

    results = []

    # =========================================================
    # FIELD ALIASES
    # =========================================================

    aliases = {
        "nationality": [
            "nationality",
            "citizenship",
            "citizen",
        ],
        "name": [
            "name",
            "full name",
            "candidate name",
            "person name",
        ],
        "date_of_birth": [
            "date of birth",
            "dob",
            "birth date",
            "born",
        ],
        "document_number": [
            "document number",
            "document no",
            "document id",
            "passport number",
            "passport no",
            "passport id",
        ],
        "gender": [
            "gender",
            "sex",
        ],
        "nationality_code": [
            "nationality code",
            "country code",
        ],
        "employee_id": [
            "employee id",
            "employee number",
            "staff id",
            "staff number",
        ],
        "blood_group": [
            "blood group",
            "blood type",
        ],
        "manager": [
            "manager",
            "reporting manager",
            "supervisor",
        ],
        "compensation": [
            "total fixed compensation",
            "fixed compensation",
            "total cost to company",
            "ctc",
            "salary",
        ],
    }


    # =========================================================
    # IDENTIFY REQUESTED FIELD(S)
    # =========================================================

    requested_fields = []

    for field, keywords in aliases.items():

        if any(
            keyword in query_lower
            for keyword in keywords
        ):
            requested_fields.append(field)

    # =========================================================
    # IDENTIFY REQUESTED PERSON(S)
    # =========================================================

    requested_people = []

    # Examples:
    # "What is Rahul Sharma's nationality?"
    # "What is Rahul Sharma nationality?"
    # "Tell me about Rahul Sharma"

    person_patterns = [
        r"\bwhat\s+is\s+(.+?)['’]s\b",
        r"\bwhat\s+are\s+(.+?)['’]s\b",
        r"\bwhat\s+is\s+(.+?)\s+(?:nationality|citizenship|"
        r"gender|passport|date of birth|dob|employee id|"
        r"blood group|manager|salary)\b",
        r"\btell\s+me\s+about\s+([A-Za-z][A-Za-z'-]*"
        r"(?:\s+[A-Za-z][A-Za-z'-]*){0,3})\b",
    ]

    for pattern in person_patterns:
        matches = re.findall(
            pattern,
            query_text,
            flags=re.IGNORECASE,
        )

        for candidate in matches:
            # Remove question prefixes if present.
            candidate = re.sub(
                r"^(?:what\s+is|what\s+are|tell\s+me\s+about)\s+",
                "",
                candidate.strip(),
                flags=re.IGNORECASE,
            )

            normalized_name = normalize_person_text(candidate)

            if (
                normalized_name
                and normalized_name not in requested_people
            ):
                requested_people.append(normalized_name)

    # =========================================================
    # FALLBACK: EXTRACT PERSON FROM SHORT TOOL QUERIES
    # =========================================================

    if not requested_people and requested_fields:
        remaining_query = query_text

        field_phrases = sorted(
            {
                alias
                for keywords in aliases.values()
                for alias in keywords
            },
            key=len,
            reverse=True,
        )

        for phrase in field_phrases:
            remaining_query = re.sub(
                r"\b" + re.escape(phrase) + r"\b",
                " ",
                remaining_query,
                flags=re.IGNORECASE,
            )

        remaining_query = re.sub(
            r"\b(what|who|is|are|the|a|an|of|for|"
            r"tell|me|about|please|find|show|get|"
            r"give|my|his|her|their)\b",
            " ",
            remaining_query,
            flags=re.IGNORECASE,
        )

        candidate = re.sub(
            r"\s+",
            " ",
            remaining_query,
        ).strip(" ?.,:'\"")

        normalized_candidate = normalize_person_text(candidate)

        if normalized_candidate:
            requested_people.append(normalized_candidate)

    print("[PERSON EXTRACTION] Query:", query_text)
    print("[PERSON EXTRACTION] Requested fields:", requested_fields)
    print("[PERSON EXTRACTION] Requested people:", requested_people)

    # Fail closed if a person-specific field query cannot identify a person.
    if requested_fields and not requested_people:
        print(
            "[PERSON EXTRACTION] Person not identified. "
            "Returning no structured-field results."
        )
        return []

    # =========================================================
    # SEARCH DOCUMENTS
    # =========================================================

    for document in documents:

        if not isinstance(document, dict):
            continue

        current_document = str(
            document.get(
                "document",
                ""
            )
        )

        if (
            document_name
            and current_document != document_name
        ):
            continue

        document_normalized = normalize_person_text(
            current_document
        )

        evidence_list = document.get(
            "evidence",
            []
        )

        if not isinstance(
            evidence_list,
            list,
        ):
            continue

        # =====================================================
        # SEARCH EVIDENCE
        # =====================================================

        for evidence in evidence_list:

            if not isinstance(
                evidence,
                dict,
            ):
                continue

            if evidence.get(
                "content_type"
            ) != "structured_field":
                continue

            # =================================================
            # NORMALIZE STRUCTURED FIELD NAMES
            # =================================================

            field = str(
                evidence.get("field", "") or ""
            ).strip().lower()

            value = evidence.get("value")

            field_aliases = {
                # Identity
                "full name": "name",
                "person name": "name",
                "person_name": "name",
                "full_name": "name",
                "employee name": "name",
                "candidate name": "name",

                # Nationality
                "citizenship": "nationality",
                "citizen": "nationality",

                # Date of birth
                "dob": "date_of_birth",
                "birth date": "date_of_birth",
                "date of birth": "date_of_birth",
                "date_of_birth": "date_of_birth",

                # Passport and document numbers
                "passport number": "document_number",
                "passport_number": "document_number",
                "passport no": "document_number",
                "passport_no": "document_number",
                "passport id": "document_number",
                "passport_id": "document_number",
                "document number": "document_number",
                "document no": "document_number",
                "document id": "document_number",

                # Employee ID
                "employee id": "employee_id",
                "employee number": "employee_id",
                "staff id": "employee_id",
                "staff number": "employee_id",

                # Other fields
                "sex": "gender",
                "blood type": "blood_group",
                "reporting manager": "manager",
                "supervisor": "manager",
            }

            field = field_aliases.get(field, field)

            # A document-number field may contain an employee ID.
            # Reclassify it only when the value has an EMP identifier format.
            if (
                field == "document_number"
                and value is not None
                and re.fullmatch(
                    r"EMP[-_ ]?[A-Z0-9]+",
                    str(value).strip(),
                    re.IGNORECASE,
                )
            ):
                field = "employee_id"

            if value is None:
                continue

            value_text = str(value).strip()

            if not value_text:
                continue


            if value is None:
                continue

            value_text = str(
                value
            ).strip()

            if not value_text:
                continue

            # =================================================
            # FIELD MATCHING
            # =================================================

            if requested_fields:

                if field not in requested_fields:
                    continue

            else:

                searchable = (
                    field
                    + " "
                    + value_text
                ).lower()

                query_words = re.findall(
                    r"\b[a-zA-Z0-9]+\b",
                    query_lower,
                )

                if not any(
                    word in searchable
                    for word in query_words
                    if len(word) > 2
                ):
                    continue

            # =================================================
            # PERSON MATCHING — USE SAME-PAGE EVIDENCE
            # =================================================

            matched_person = None

            if requested_people:

                page_context_parts = []

                evidence_page = str(
                    evidence.get("page", "")
                ).strip()

                # Only use evidence from the same document page.
                for page_item in evidence_list:
                    if not isinstance(page_item, dict):
                        continue

                    item_page = str(
                        page_item.get("page", "")
                    ).strip()

                    if item_page != evidence_page:
                        continue

                    # Include OCR, text, and vision content.
                    for key in (
                        "content",
                        "text",
                        "description",
                    ):
                        item_content = page_item.get(key)

                        if item_content:
                            page_context_parts.append(
                                str(item_content)
                            )

                    # Include identity and structured fields.
                    for key in (
                        "field",
                        "value",
                        "matched_person",
                        "person",
                        "person_name",
                        "full_name",
                        "name",
                        "subject",
                    ):
                        item_value = page_item.get(key)

                        if item_value is not None:
                            page_context_parts.append(
                                str(item_value)
                            )

                page_context = normalize_person_text(
                    " ".join(page_context_parts)
                )

                print("[PERSON DEBUG] Requested people:", requested_people)
                print("[PERSON DEBUG] Evidence page:", repr(evidence_page))
                print("[PERSON DEBUG] Page context preview:", page_context[:500])
                print("[PERSON DEBUG] Match result:", [
                    person_name_matches(person, page_context)
                    for person in requested_people
                ])

                for person in requested_people:
                    person_normalized = normalize_person_text(
                        person
                    )

                    if not person_normalized:
                        continue

                    if person_name_matches(
                        person_normalized,
                        page_context,
                    ):
                        matched_person = person_normalized
                        break

                # First choice: identity must be established from the same page.
                # Some ingestion pipelines, however, store a structured field
                # with a missing/different page number while the explicit name
                # field is still present elsewhere in the same document.
                # Permit a document-level fallback ONLY when that document has
                # exactly one distinct explicit name identity. This avoids
                # attaching one person's nationality to another person in a
                # multi-person document.
                if matched_person is None:
                    explicit_names = set()

                    for identity_item in evidence_list:
                        if not isinstance(identity_item, dict):
                            continue

                        identity_field = normalize_person_text(
                            identity_item.get("field", "")
                        )
                        identity_value = identity_item.get("value")

                        if identity_value is None:
                            continue

                        # Only explicit person-name fields qualify as identity
                        # anchors; do not use arbitrary mentions in prose.
                        if identity_field in {
                            "name", "full name", "person name",
                            "person_name", "full_name", "employee name",
                            "candidate name", "applicant name",
                        }:
                            normalized_identity = normalize_person_text(
                                identity_value
                            )
                            if normalized_identity:
                                explicit_names.add(normalized_identity)

                    if len(explicit_names) == 1:
                        only_identity = next(iter(explicit_names))
                        for person in requested_people:
                            if person_name_matches(person, only_identity):
                                matched_person = person
                                break

                # Never return an identity field unless the requested person
                # is established on the same page or by a unique explicit name
                # anchor within this document.
                if matched_person is None:
                    continue

            # =================================================
            # BUILD RESULT
            # =================================================

            result = {
                "document": current_document,
                "page": evidence.get(
                    "page"
                ),
                "content_type": "structured_field",
                "field": field,
                "value": value_text,
                "source": evidence.get(
                    "source",
                    "structured_field",
                ),
                "confidence": evidence.get(
                    "confidence"
                ),
            }

            if matched_person:

                result[
                    "matched_person"
                ] = matched_person

            results.append(
                result
            )
    print("[DEBUG] Structured search results:", results)
    return results[:15]

# =========================================================
# TOOL 5 — VISION SEARCH
# =========================================================

def search_vision(
    query: str,
    document_name: str | None = None
) -> list[dict[str, Any]]:
    """
    Search visual/vision-derived evidence.

    Vision evidence can contain descriptions of:

    - photographs
    - signatures
    - stamps
    - logos
    - diagrams
    - charts
    - handwriting
    - document layout
    - other clearly visible visual elements

    The function first searches already stored vision evidence.

    If suitable vision evidence does not exist, it can perform
    bounded on-demand vision extraction on a small number of
    candidate PDF pages.
    """

    if not query or not query.strip():
        return []

    documents = get_processed_documents()

    query_lower = query.lower()

    query_words = [
        word.lower()
        for word in re.findall(
            r"\b[a-zA-Z0-9]+\b",
            query
        )
        if len(word) > 2
    ]

    results: list[dict[str, Any]] = []

    # =========================================================
    # STEP 1 — SEARCH STORED VISION EVIDENCE
    # =========================================================

    for document in documents:

        if not isinstance(document, dict):
            continue

        current_document = document.get(
            "document"
        )

        if (
            document_name
            and current_document != document_name
        ):
            continue

        evidence_list = document.get(
            "evidence",
            []
        )

        if not isinstance(evidence_list, list):
            continue

        for evidence in evidence_list:

            if not isinstance(evidence, dict):
                continue

            content_type = evidence.get(
                "content_type"
            )

            if content_type != "vision":
                continue

            content = evidence.get(
                "content",
                ""
            )

            if not content:
                continue

            content_text = str(
                content
            )

            content_lower = (
                content_text.lower()
            )

            score = 0

            for word in query_words:

                if word in content_lower:
                    score += 1

            # Generic visual questions should still
            # be able to retrieve vision evidence.
            generic_visual_words = [
                "image",
                "photo",
                "photograph",
                "picture",
                "signature",
                "stamp",
                "logo",
                "diagram",
                "chart",
                "visual",
                "shows",
                "visible",
                "look",
            ]

            is_visual_query = any(
                word in query_lower
                for word in generic_visual_words
            )

            if (
                query_words
                and score == 0
                and not is_visual_query
            ):
                continue

            results.append(
                {
                    "document": current_document,
                    "page": evidence.get(
                        "page"
                    ),
                    "content_type": "vision",
                    "content": content_text[:3000],
                    "source": evidence.get(
                        "source",
                        "vision"
                    ),
                    "confidence": evidence.get(
                        "confidence"
                    ),
                    "score": score,
                }
            )

    # =========================================================
    # STEP 2 — SORT STORED VISION EVIDENCE
    # =========================================================

    results.sort(
        key=lambda item: item.get(
            "score",
            0
        ),
        reverse=True,
    )

    if results:
        return results[:8]

    # =========================================================
    # STEP 3 — BOUNDED ON-DEMAND VISION
    # =========================================================
    #
    # Only PDF pages are processed here.
    #
    # Existing ingestion normally already creates vision
    # evidence for image documents.
    #
    # Maximum candidate pages = 3.
    # =========================================================

    try:

        import fitz

        from agent.document_agent import (
            render_pdf_page,
            vision_extract_document,
        )

    except Exception as exc:

        print(
            f"Vision imports failed: {exc}"
        )

        return []

    candidate_pages = []

    # =========================================================
    # Find candidate pages using existing evidence
    # =========================================================

    for document in documents:

        if not isinstance(document, dict):
            continue

        current_document = document.get(
            "document"
        )

        if (
            document_name
            and current_document != document_name
        ):
            continue

        file_type = str(
            document.get(
                "file_type",
                ""
            )
        ).lower()

        document_path = document.get(
            "path"
        )

        if not document_path:

            # Some stored documents use "file"
            # or "document_path".
            document_path = document.get(
                "file"
            )

        if not document_path:

            document_path = document.get(
                "document_path"
            )

        if not document_path:
            continue

        # -----------------------------------------------------
        # Only process PDF files here.
        # -----------------------------------------------------

        if (
            file_type
            and file_type != ".pdf"
            and "pdf" not in file_type
        ):
            continue

        evidence_list = document.get(
            "evidence",
            []
        )

        if not isinstance(evidence_list, list):
            evidence_list = []

        # -----------------------------------------------------
        # Look for text/OCR/table evidence containing
        # query words.
        # -----------------------------------------------------

        scored_pages = {}

        for evidence in evidence_list:

            if not isinstance(evidence, dict):
                continue

            page = evidence.get(
                "page"
            )

            if page is None:
                continue

            content = evidence.get(
                "content",
                ""
            )

            if isinstance(content, dict):
                content = json.dumps(
                    content,
                    ensure_ascii=False
                )

            content_text = str(
                content
            ).lower()

            page_score = 0

            for word in query_words:

                if word in content_text:
                    page_score += 1

            if page_score > 0:

                scored_pages[page] = (
                    scored_pages.get(
                        page,
                        0
                    )
                    + page_score
                )

        # -----------------------------------------------------
        # Add best matching pages.
        # -----------------------------------------------------

        ranked_pages = sorted(
            scored_pages.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        for page, score in ranked_pages[:3]:

            candidate_pages.append(
                {
                    "document": current_document,
                    "path": document_path,
                    "page": page,
                    "score": score,
                }
            )

        # -----------------------------------------------------
        # If no page matched the query, inspect first page.
        # -----------------------------------------------------

        if not ranked_pages:

            candidate_pages.append(
                {
                    "document": current_document,
                    "path": document_path,
                    "page": 1,
                    "score": 0,
                }
            )

    # =========================================================
    # Maximum 3 pages total
    # =========================================================

    candidate_pages = candidate_pages[:3]

    if not candidate_pages:
        return []

    # =========================================================
    # Run vision extraction
    # =========================================================

    for candidate in candidate_pages:

        try:

            path = Path(
                candidate["path"]
            )

            page_number = int(
                candidate["page"]
            )

            # -------------------------------------------------
            # fitz uses zero-based page indexes.
            # -------------------------------------------------

            pdf = fitz.open(
                str(path)
            )

            if (
                page_number < 1
                or page_number > len(pdf)
            ):
                pdf.close()
                continue

            page = pdf[
                page_number - 1
            ]

            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(
                    2,
                    2
                ),
                alpha=False,
            )

            image_bytes = pixmap.tobytes(
                "png"
            )

            pdf.close()

            # -------------------------------------------------
            # Existing helper accepts an image object.
            # -------------------------------------------------

            from PIL import Image
            from io import BytesIO

            image = Image.open(
                BytesIO(
                    image_bytes
                )
            )

            vision_evidence = (
                vision_extract_document(
                    image=image,
                    document_name=candidate[
                        "document"
                    ],
                    page=page_number,
                )
            )

            if not vision_evidence:
                continue

            if not isinstance(
                vision_evidence,
                list
            ):
                continue

            for evidence in vision_evidence:

                if not isinstance(
                    evidence,
                    dict
                ):
                    continue

                if evidence.get(
                    "content_type"
                ) != "vision":
                    continue

                content = evidence.get(
                    "content",
                    ""
                )

                if not content:
                    continue

                results.append(
                    {
                        **evidence,
                        "score": candidate.get(
                            "score",
                            0
                        ),
                    }
                )

        except Exception as exc:

            print(
                "On-demand vision failed "
                f"for {candidate.get('document')} "
                f"page {candidate.get('page')}: "
                f"{exc}"
            )

    return results[:8]


# =========================================================
# TOOL DEFINITIONS
# =========================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": (
                "Search normal selectable document text "
                "using hybrid BM25 and vector retrieval "
                "followed by CrossEncoder reranking. "
                "Use this for paragraphs, descriptions, education, "
                "general statements, policies, dates, explanations, "
                "and other prose. "
                "Do NOT use this as the primary tool when the requested "
                "information is clearly a table row or table-based "
                "numeric data. In those cases use search_tables."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "The information that needs "
                            "to be found."
                        ),
                    },
                    "document_name": {
                        "type": "string",
                        "description": (
                            "Optional exact document name. "
                            "Use an empty string when searching "
                            "all uploaded documents."
                        ),
                    },
                },
                "required": [
                    "query",

                ],
            },
        },
    },

    {
        "type": "function",
        "function": {
            "name": "search_tables",
            "description": (
                "Search extracted tables and table rows. "
                "MUST be used when the question asks for information "
                "that is presented in a table, including nutrition facts, "
                "food items, prices, salary or compensation breakdowns, "
                "financial values, product specifications, schedules, "
                "comparisons, or multiple numeric fields from the same row. "
                "For example, if the user asks for the calories, total fat, "
                "sodium, and protein of a Big Mac, use search_tables first. "
                "Do NOT use search_text first for table-row questions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "The table information being requested."
                        ),
                    },
                    "document_name": {
                        "type": "string",
                        "description": (
                            "Optional exact document name. "
                            "Use an empty string for all documents."
                        ),
                    },
                },
                "required": [
                    "query",

                ],
            },
        },
    },

    {
        "type": "function",
        "function": {
            "name": "search_ocr",
            "description": (
                "Search OCR-derived evidence from scanned "
                "documents and scanned pages. "
                "Use this when normal text extraction may "
                "not contain the requested information."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "The information being searched for."
                        ),
                    },
                    "document_name": {
                        "type": "string",
                        "description": (
                            "Optional exact document name. "
                            "Use an empty string for all documents."
                        ),
                    },
                },
                "required": [
                    "query",

                ],
            },
        },
    },

    {
        "type": "function",
        "function": {
            "name": "search_structured_fields",
            "description": (
                "Search explicitly extracted structured "
                "document fields such as name, nationality, "
                "date of birth, document number, passport "
                "number, gender, and nationality code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "The structured information being requested."
                        ),
                    },
                    "document_name": {
                        "type": "string",
                        "description": (
                            "Optional exact document name. "
                            "Use an empty string for all documents."
                        ),
                    },
                },
                "required": [
                    "query",

                ],
            },
        },
    },

    {
        "type": "function",
        "function": {
            "name": "search_vision",
            "description": (
                "Search visual evidence extracted from "
                "document images/pages. Use this when the "
                "question requires understanding visible "
                "photographs, signatures, stamps, logos, "
                "diagrams, charts, handwriting, or visual "
                "document layout."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "The visual information being requested."
                        ),
                    },
                    "document_name": {
                        "type": "string",
                        "description": (
                            "Optional exact document name. "
                            "Use an empty string for all documents."
                        ),
                    },
                },
                "required": [
                    "query",
                ],
            },
        },
    },
]


# =========================================================
# TOOL EXECUTION
# =========================================================

def execute_tool(
    tool_name: str,
    arguments: dict[str, Any]
) -> list[dict[str, Any]]:
    """
    Execute an agent tool safely.

    Guarantees:
    - arguments is always a dictionary
    - tool result is always a list
    - None results are converted to []
    - invalid result items are removed
    """

    if not isinstance(arguments, dict):
        arguments = {}

    query = str(
        arguments.get(
            "query",
            ""
        ) or ""
    ).strip()

    document_name = str(
        arguments.get(
            "document_name",
            ""
        ) or ""
    ).strip()

    if not document_name:
        document_name = None

    try:

        if tool_name == "search_text":

            result = search_text(
                query=query,
                document_name=document_name,
            )

        elif tool_name == "search_tables":

            result = search_tables(
                query=query,
                document_name=document_name,
            )

        elif tool_name == "search_ocr":

            result = search_ocr(
                query=query,
                document_name=document_name,
            )

        elif tool_name == "search_structured_fields":

            result = search_structured_fields(
                query=query,
                document_name=document_name,
            )

        elif tool_name == "search_vision":

            result = search_vision(
                query=query,
                document_name=document_name,
            )

        else:

            print(
                f"Unknown tool requested: {tool_name}"
            )

            return []

    except Exception as exc:

        print(
            f"Tool execution failed: "
            f"{tool_name}: {exc}"
        )

        return []

    # ---------------------------------------------------------
    # Normalize tool output
    # ---------------------------------------------------------

    if result is None:

        print(
            f"Tool {tool_name} returned None. "
            f"Converting to empty evidence list."
        )

        return []

    if not isinstance(result, list):

        print(
            f"Tool {tool_name} returned unexpected "
            f"type: {type(result).__name__}"
        )

        return []

    # ---------------------------------------------------------
    # Keep only dictionary evidence
    # ---------------------------------------------------------

    safe_result = []

    for item in result:

        if isinstance(item, dict):

            safe_result.append(
                item
            )

    return safe_result

# =========================================================
# EVIDENCE COMPACTION
# =========================================================

def compact_evidence(
    evidence: list[dict[str, Any]],
    max_items: int = 20,
    max_chars_per_item: int = 1800,
) -> list[dict[str, Any]]:
    """
    Convert heterogeneous tool results into a small,
    consistent evidence representation for the LLM.

    This prevents huge OCR/table outputs from consuming
    the entire model context.
    """

    compacted = []

    if not isinstance(
        evidence,
        list
    ):
        return compacted

    for item in evidence:

        if not isinstance(
            item,
            dict
        ):
            continue

        document = item.get(
            "document"
        )

        page = item.get(
            "page"
        )

        content_type = item.get(
            "content_type"
        )

        # =====================================================
        # Structured field
        # =====================================================


        if content_type == "structured_field":
            compacted.append(
                {
                    "document": document,
                    "page": page,
                    "type": "structured_field",
                    "field": item.get("field"),
                    "value": item.get("value"),
                    "confidence": item.get("confidence"),
                    "source": item.get("source"),

                    # Preserve the person linked to this field.
                    "matched_person": item.get("matched_person"),
                }
            )

        # =====================================================
        # Table row
        # =====================================================

        elif content_type == "table_row":

            compacted.append(
                {
                    "document": document,
                    "page": page,
                    "type": "table_row",
                    "item": item.get(
                        "item"
                    ),
                    "restaurant": item.get(
                        "restaurant"
                    ),
                    "data": item.get(
                        "data"
                    ),
                }
            )

        # =====================================================
        # Vision
        # =====================================================

        elif content_type == "vision":

            content = str(
                item.get(
                    "content",
                    ""
                )
            )

            compacted.append(
                {
                    "document": document,
                    "page": page,
                    "type": "vision",
                    "content": content[
                        :max_chars_per_item
                    ],
                    "confidence": item.get(
                        "confidence"
                    ),
                    "source": item.get(
                        "source"
                    ),
                }
            )

        # =====================================================
        # OCR
        # =====================================================

        elif content_type == "ocr":

            content = str(
                item.get(
                    "content",
                    ""
                )
            )

            compacted.append(
                {
                    "document": document,
                    "page": page,
                    "type": "ocr",
                    "content": content[
                        :max_chars_per_item
                    ],
                    "confidence": item.get(
                        "confidence"
                    ),
                    "source": item.get(
                        "source"
                    ),
                }
            )

        # =====================================================
        # Normal text
        # =====================================================

        else:

            content = item.get(
                "content"
            )

            if content is None:
                content = item.get(
                    "text",
                    ""
                )

            if isinstance(
                content,
                dict
            ):
                content = json.dumps(
                    content,
                    ensure_ascii=False
                )

            content = str(
                content
            )

            compacted.append(
                {
                    "document": document,
                    "page": page,
                    "type": content_type
                    or "text",
                    "content": content[
                        :max_chars_per_item
                    ],
                    "score": item.get(
                        "score"
                    ),
                    "reranker_score": item.get(
                        "reranker_score"
                    ),
                }
            )

        if len(compacted) >= max_items:
            break

    return compacted

# =========================================================
# PERSON / DOCUMENT EVIDENCE FILTERING
# =========================================================

def normalize_person_text(
    value: Any
) -> str:
    """
    Normalize names/documents for reliable matching.
    """

    if value is None:
        return ""

    text = str(value).lower()

    text = text.replace(
        "’",
        "'"
    )

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()

def person_name_matches(
    requested_name: str,
    evidence_text: str,
) -> bool:
    """
    Match a requested name when all its name tokens
    appear in the evidence, even if a middle name exists.
    """
    requested = normalize_person_text(requested_name)
    evidence = normalize_person_text(evidence_text)

    if not requested or not evidence:
        return False

    requested_tokens = requested.split()
    evidence_tokens = set(evidence.split())

    # Every requested name token must be present.
    # Example: "nikhil raut" matches "nikhil laxman raut".
    return all(
        token in evidence_tokens
        for token in requested_tokens
    )

def extract_person_targets(
    question: str
) -> list[str]:
    """
    Extract likely person names from questions.

    Supports full names such as Rahul Sharma and
    single names such as Rahul, including possessive forms.
    """

    question = str(question or "").strip()

    if not question:
        return []

    normalized = question.replace("’", "'").replace("â€™", "'")
    people = []

    def add_person(name: str) -> None:
        normalized_name = normalize_person_text(name)

        if normalized_name and normalized_name not in people:
            people.append(normalized_name)

    # Pattern 1: Full possessive names, e.g. Rahul Sharma's.
    possessive_matches = re.findall(
        r"\b([A-Z][a-zA-Z]{2,}(?:\s+[A-Z][a-zA-Z]{2,})*)['’]s\b",
        normalized,
    )

    for name in possessive_matches:
        add_person(name)

    # Pattern 2: Explicitly named people, e.g.
    # "a person named Unknown Test Person".
    named_person_matches = re.findall(
        r"\b(?:person|individual|candidate|employee|applicant)"
        r"\s+named\s+"
        r"([A-Z][a-zA-Z'-]{2,}"
        r"(?:\s+[A-Z][a-zA-Z'-]{2,}){0,2})\b",
        normalized,
    )

    for name in named_person_matches:
        add_person(name)

    # Pattern 2: Names following common question phrases.
    # Capture up to two capitalized name parts, but not the
    # lowercase field being asked about.
    question_patterns = [
        r"\bwhat\s+is\s+([A-Z][a-zA-Z]{2,}(?:\s+[A-Z][a-zA-Z]{2,})?)\b",
        r"\bwhat\s+are\s+([A-Z][a-zA-Z]{2,}(?:\s+[A-Z][a-zA-Z]{2,})?)\b",
        r"\bwho\s+is\s+([A-Z][a-zA-Z]{2,}(?:\s+[A-Z][a-zA-Z]{2,})?)\b",
        r"\btell\s+me\s+about\s+([A-Z][a-zA-Z]{2,}(?:\s+[A-Z][a-zA-Z]{2,})?)\b",
        r"\bfor\s+([A-Z][a-zA-Z]{2,}(?:\s+[A-Z][a-zA-Z]{2,})?)\b",
    ]

    for pattern in question_patterns:
        matches = re.findall(pattern, normalized)

        for name in matches:
            add_person(name)

    # Remove a shorter name if it is already contained as a
    # complete part of a longer extracted name.
    full_names = [
        name for name in people
        if " " in name
    ]

    people = [
        name for name in people
        if not any(
            name != full_name
            and name in full_name.split()
            for full_name in full_names
        )
    ]

    return people

def evidence_text(
    item: dict[str, Any]
) -> str:
    """
    Convert all useful evidence fields into one searchable string.

    This is used for:
    - person detection
    - document detection
    - relevance filtering
    - structured-field matching
    - OCR matching
    - table matching

    IMPORTANT:
    matched_person is included so structured-field
    evidence can be correctly associated with the
    requested person.
    """

    if not isinstance(
        item,
        dict
    ):
        return ""

    parts = []

    # ---------------------------------------------------------
    # Standard evidence fields
    # ---------------------------------------------------------

    for key in [
        "document",
        "content",
        "text",
        "field",
        "value",
        "item",
        "restaurant",
        "matched_person",
        "person",
        "name",
    ]:

        value = item.get(
            key
        )

        if value is None:
            continue

        if isinstance(
            value,
            dict
        ):

            value = json.dumps(
                value,
                ensure_ascii=False
            )

        elif isinstance(
            value,
            list
        ):

            value = json.dumps(
                value,
                ensure_ascii=False
            )

        parts.append(
            str(value)
        )

    # ---------------------------------------------------------
    # Table / structured data
    # ---------------------------------------------------------

    data = item.get(
        "data"
    )

    if data is not None:

        if isinstance(
            data,
            dict
        ):

            parts.append(
                json.dumps(
                    data,
                    ensure_ascii=False
                )
            )

        elif isinstance(
            data,
            list
        ):

            parts.append(
                json.dumps(
                    data,
                    ensure_ascii=False
                )
            )

        else:

            parts.append(
                str(data)
            )

    # ---------------------------------------------------------
    # Final normalization
    # ---------------------------------------------------------

    return normalize_person_text(
        " ".join(parts)
    )


def build_person_document_map(
    evidence: list[dict[str, Any]],
    people: list[str]
) -> dict[str, set[str]]:
    """
    Build:

        person -> documents

    from the available evidence.

    This function ALWAYS returns a dictionary.
    It must NEVER return None.
    """

    # ---------------------------------------------------------
    # Always initialize a valid dictionary
    # ---------------------------------------------------------

    person_documents: dict[str, set[str]] = {}


    # ---------------------------------------------------------
    # Normalize people
    # ---------------------------------------------------------

    if not isinstance(
        people,
        list
    ):
        people = []


    normalized_people = []

    for person in people:

        if person is None:
            continue

        normalized_person = normalize_person_text(
            person
        )

        if not normalized_person:
            continue

        if normalized_person not in normalized_people:

            normalized_people.append(
                normalized_person
            )

            person_documents[
                normalized_person
            ] = set()


    # ---------------------------------------------------------
    # No people
    # ---------------------------------------------------------

    if not normalized_people:

        return person_documents


    # ---------------------------------------------------------
    # Validate evidence
    # ---------------------------------------------------------

    if not isinstance(
        evidence,
        list
    ):

        return person_documents


    # ---------------------------------------------------------
    # Build person -> document mapping
    # ---------------------------------------------------------

    for item in evidence:

        if not isinstance(
            item,
            dict
        ):
            continue


        document = item.get(
            "document",
            ""
        )


        if document is None:
            document = ""


        document = str(
            document
        ).strip()


        if not document:
            continue


        # -----------------------------------------------------
        # Create searchable evidence text
        # -----------------------------------------------------

        document_text = normalize_person_text(
        document
    )

        content_text = evidence_text(
            item
        )

        combined_text = (
            document_text
            + " "
            + content_text
        )


        # -----------------------------------------------------
        # Check every requested person
        # -----------------------------------------------------

        for person in normalized_people:

            person_pattern = (
                rf"(?<![a-z0-9])"
                rf"{re.escape(person)}"
                rf"(?![a-z0-9])"
            )


            if re.search(
                person_pattern,
                combined_text
            ):

                person_documents[
                    person
                ].add(
                    document
                )

    # ---------------------------------------------------------
    # IMPORTANT:
    #
    # ALWAYS return the dictionary.
    # ---------------------------------------------------------

    return person_documents


def evidence_belongs_to_person(
    item: dict[str, Any],
    person: str,
    person_documents: dict[str, set[str]] | None
) -> bool:
    """
    Associate evidence with a requested person only when the
    evidence itself contains a matching identity.

    Do not use document-level association as proof of identity:
    a document may mention multiple people or contain unrelated
    identity records.
    """

    if not isinstance(item, dict):
        return False

    person = normalize_person_text(person)

    if not person:
        return False

    # 1. Prefer explicit identity metadata on this evidence item.
    identity_parts = []

    for key in (
        "matched_person",
        "person",
        "person_name",
        "full_name",
        "name",
        "subject",
    ):
        value = item.get(key)

        if value is not None:
            value = str(value).strip()

            # Ignore empty and null-like metadata.
            if value and value.casefold() not in {
                "none", "null", "unknown", "n/a"
            }:
                identity_parts.append(value)

    identity_text = normalize_person_text(
        " ".join(identity_parts)
    )

    if identity_text and person_name_matches(person, identity_text):
        return True

    # 2. Otherwise, require the requested person's name to appear
    # in THIS evidence item's content, not merely elsewhere in
    # a document associated with that person.
    content = evidence_text(item)

    if content:
        normalized_content = normalize_person_text(
            str(content)
        )

        if normalized_content and person_name_matches(
            person,
            normalized_content
        ):
            return True

    # 3. A matching document filename or a document-level mapping
    # alone is not sufficient proof of identity.
    return False


def deduplicate_evidence(
    evidence: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    Remove duplicate evidence records.

    Retrieval can return the same chunk more than once.
    """

    unique = []

    seen = set()

    for item in evidence:

        if not isinstance(
            item,
            dict
        ):
            continue

        key = json.dumps(
            item,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )

        if key in seen:
            continue

        seen.add(
            key
        )

        unique.append(
            item
        )

    return unique


def filter_evidence_for_question(
    question: str,
    evidence: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    Filter evidence according to the people explicitly
    mentioned in the question.

    IMPORTANT:

    This function does NOT modify retrieval.

    It only controls which already-retrieved evidence is
    allowed into the final answer stage.
    """

    if not evidence:
        return []

    people = extract_person_targets(
        question
    )

    # ---------------------------------------------------------
    # No identifiable person in question.
    #
    # Don't aggressively filter because this may be a generic
    # document question.
    # ---------------------------------------------------------

    if not people:

        return deduplicate_evidence(
            evidence
        )

    # ---------------------------------------------------------
    # Build person -> document mapping.
    # ---------------------------------------------------------

    person_documents = (
        build_person_document_map(
            evidence,
            people
        )
    )

    print("\nPERSON FILTER DEBUG")
    print("Requested people:", people)
    print("Person-document map:", person_documents)

    for item in evidence[:10]:
        print("\nEvidence sample:")
        print("Document:", item.get("document"))
        print("Type:", item.get("type") or item.get("content_type"))
        print("Matched person:", item.get("matched_person"))
        print("Person:", item.get("person"))
        print("Content:", str(evidence_text(item))[:250])

        for person in people:
            print(
                "Belongs to",
                person,
                ":",
                evidence_belongs_to_person(
                    item,
                    person,
                    person_documents,
                ),
            )

    filtered = []

    # ---------------------------------------------------------
    # Evaluate every evidence item.
    # ---------------------------------------------------------

    for item in evidence:

        if not isinstance(
            item,
            dict
        ):
            continue

        matched_people = []

        for person in people:

            if evidence_belongs_to_person(
                item,
                person,
                person_documents
            ):

                matched_people.append(
                    person
                )

        # -----------------------------------------------------
        # Keep evidence only if it belongs to one of the
        # explicitly requested people.
        # -----------------------------------------------------

        if matched_people:

            copied_item = dict(
                item
            )

            copied_item[
                "_matched_people"
            ] = matched_people

            filtered.append(
                copied_item
            )

    # ---------------------------------------------------------
    # Deduplicate after filtering.
    # ---------------------------------------------------------

    filtered = deduplicate_evidence(
        filtered
    )

    # ---------------------------------------------------------
    # Remove internal field before final model.
    # ---------------------------------------------------------

    cleaned = []

    for item in filtered:

        if not isinstance(
            item,
            dict
        ):
            continue

        item = dict(
            item
        )

        item.pop(
            "_matched_people",
            None
        )

        cleaned.append(
            item
        )

    return cleaned

# ============================================================
# QUESTION-SPECIFIC EVIDENCE RELEVANCE FILTERING
# ============================================================

CONCEPT_ALIASES = {
    "education": {
        "education",
        "educational",
        "degree",
        "degrees",
        "qualification",
        "qualifications",
        "academic",
        "academics",
        "university",
        "college",
        "school",
        "master",
        "masters",
        "bachelor",
        "bachelors",
        "mca",
        "bca",
        "mba",
        "phd",
        "course",
        "courses",
        "specialization",
    },

    "nutrition": {
        "nutrition",
        "nutritional",
        "calories",
        "calorie",
        "cal",
        "fat",
        "total_fat",
        "total fat",
        "saturated_fat",
        "sat_fat",
        "saturated fat",
        "trans_fat",
        "trans fat",
        "cholesterol",
        "sodium",
        "carbohydrate",
        "carbohydrates",
        "carb",
        "carbs",
        "total_carb",
        "total carb",
        "fiber",
        "sugar",
        "protein",
        "vitamin",
        "vit_a",
        "vit_c",
        "calcium",
    },

    "nationality": {
        "nationality",
        "national",
        "citizenship",
        "citizen",
        "country",
        "indian",
        "india",
        "nationality_code",
    },

    "experience": {
        "experience",
        "experienced",
        "employment",
        "employed",
        "work",
        "working",
        "career",
        "professional",
        "company",
        "companies",
        "role",
        "roles",
        "designation",
        "position",
        "job",
        "jobs",
        "years",
        "months",
    },

    "skills": {
        "skill",
        "skills",
        "technology",
        "technologies",
        "technical",
        "programming",
        "framework",
        "frameworks",
        "tools",
        "languages",
        "python",
        "java",
        "sql",
        "machine",
        "learning",
        "deep",
        "ai",
        "genai",
    },

    "date_of_birth": {
        "date",
        "birth",
        "dob",
        "born",
        "birthday",
    },

    "passport_number": {
        "passport",
        "passport_number",
        "passport_no",
        "passport_number",
        "document_number",
        "document_no",
        "document",
        "id_number",
        "id_no",
    },

    "name": {
        "name",
        "full_name",
        "given_name",
        "surname",
        "family_name",
    },

    "compensation": {
        "compensation",
        "salary",
        "salaries",
        "pay",
        "payment",
        "ctc",
        "package",
        "fixed",
        "fixed_pay",
        "fixed_compensation",
        "annual_compensation",
        "basic_salary",
        "gross_salary",
        "total_compensation",
        "remuneration",
    },

    "address": {
        "address",
        "location",
        "residence",
        "residential",
        "city",
        "state",
        "country",
        "pincode",
        "pin",
        "postal",
        "zip",
    },

    "phone": {
        "phone",
        "mobile",
        "telephone",
        "contact",
        "number",
    },

    "email": {
        "email",
        "mail",
        "email_address",
    },

    "employee_id": {
        "employee id",
        "employee number",
        "staff id",
        "staff number",
    },

    "blood_group": {
        "blood group",
        "blood type",
    },

    "manager": {
        "manager",
        "reporting manager",
        "supervisor",
    },

    "organization": {
        "organization",
        "organisation",
        "company",
        "employer",
        "institute",
        "institution",
        "university",
        "college",
    },

        "project_status": {
        "project",
        "projects",
        "project module",
        "module",
        "modules",
        "completion",
        "completed",
        "percentage",
        "percent",
        "status",
        "in progress",
        "milestone",
        "milestones",
    },

}

def normalize_relevance_text(value):
    """
    Normalize text for lightweight lexical relevance matching.

    Removes punctuation so questions such as:

        "What is Nikhil's nationality?"

    correctly become:

        "what is nikhil s nationality"

    Numbers are preserved because document numbers,
    dates, compensation values, etc. can be important.
    """

    if value is None:
        return ""

    text = str(value).lower()

    # Normalize curly apostrophe.
    text = text.replace("’", "'")

    # Replace every non-alphanumeric character with a space.
    # This fixes words such as:
    #
    # nationality?
    # education,
    # passport-number
    #
    # while preserving numbers.
    text = re.sub(
        r"[^a-z0-9]+",
        " ",
        text,
    )

    return " ".join(
        text.split()
    )

def extract_requested_concepts(question):
    """
    Identify the information concepts requested by the question.

    This is NOT tool routing.
    It is only used after retrieval to decide which evidence
    is most relevant to the final answer.
    """
    normalized_question = normalize_relevance_text(question)

    question_words = set(normalized_question.split())

    concepts = []

    for concept, aliases in CONCEPT_ALIASES.items():
        normalized_aliases = {
            normalize_relevance_text(alias)
            for alias in aliases
        }

        matched = False

        # Exact phrase match.
        for alias in normalized_aliases:
            if " " in alias and alias in normalized_question:
                matched = True
                break

        # Single-word match.
        if not matched:
            if question_words.intersection(
                {
                    alias
                    for alias in normalized_aliases
                    if " " not in alias
                }
            ):
                matched = True

        if matched:
            concepts.append(concept)

    return concepts

def evidence_field_text(item):
    """
    Return the field/key portion of structured evidence.
    """
    if not isinstance(item, dict):
        return ""

    values = []

    for key in [
        "field",
        "key",
        "field_name",
        "question",
        "label",
        "section",
    ]:
        value = item.get(key)

        if value:
            values.append(str(value))

    return normalize_relevance_text(" ".join(values))


def concept_alias_matches(concept, text):
    """
    Return the number of aliases for a concept that appear in text.
    """
    if not text:
        return 0

    aliases = CONCEPT_ALIASES.get(concept, set())

    normalized_text = normalize_relevance_text(text)

    matches = 0

    for alias in aliases:
        normalized_alias = normalize_relevance_text(alias)

        if not normalized_alias:
            continue

        if normalized_alias in normalized_text:
            matches += 1

    return matches


def score_evidence_relevance(item, requested_concepts):
    """
    Score evidence according to the concepts requested by the user.

    Important:
    - Structured fields get strong priority.
    - Concept/field matches matter more than the existing reranker score.
    - We do NOT require the exact word from the question to exist.
    """

    if not requested_concepts:
        return 0.0

    full_text = evidence_text(item)
    field_text = evidence_field_text(item)

    if not full_text:
        return 0.0

    content_type = str(
        item.get("content_type", "")
    ).lower()

    score = 0.0

    for concept in requested_concepts:

        # --------------------------------------------------------
        # 1. Strong match in structured field name
        # --------------------------------------------------------
        field_matches = concept_alias_matches(
            concept,
            field_text,
        )

        if field_matches:
            score += 100
            score += min(field_matches * 5, 20)

        # --------------------------------------------------------
        # 2. Match in complete evidence
        # --------------------------------------------------------
        text_matches = concept_alias_matches(
            concept,
            full_text,
        )

        if text_matches:
            score += min(text_matches * 12, 48)

        # --------------------------------------------------------
        # 3. Strong bonus for structured fields
        # --------------------------------------------------------
        if content_type in {
            "structured_field",
            "structured",
        } and (
            field_matches or text_matches
        ):
            score += 60

        # --------------------------------------------------------
        # 4. Table evidence
        # --------------------------------------------------------
        if content_type in {
            "table",
            "table_row",
        } and (
            field_matches or text_matches
        ):
            score += 35

        # --------------------------------------------------------
        # 5. OCR evidence
        # --------------------------------------------------------
        if content_type in {
            "ocr",
            "ocr_text",
        } and (
            field_matches or text_matches
        ):
            score += 20

        # --------------------------------------------------------
        # 6. Vision evidence
        # --------------------------------------------------------
        if content_type == "vision" and (
            field_matches or text_matches
        ):
            score += 20

    return score


def deduplicate_relevant_evidence(evidence):
    """
    Remove exact and near-duplicate evidence while keeping
    the strongest copy.

    Near-duplicate matching is intentionally limited to
    textual/OCR evidence so that structured fields and
    tables are not accidentally merged.
    """

    if not evidence:
        return []

    # Evidence types where near-duplicate comparison is safe.
    TEXT_TYPES = {
        "",
        "text",
        "normal",
        "document_text",
        "ocr",
        "ocr_text",
    }

    # First remove exact duplicates.
    exact_groups = {}

    for item in evidence:

        if not isinstance(item, dict):
            continue

        content = normalize_relevance_text(
            evidence_text(item)
        )

        if not content:
            continue

        content_type = str(
            item.get("type", "")
        ).strip().lower()

        key = (
            content_type,
            content,
        )

        score = float(
            item.get("_relevance_score", 0.0)
        )

        reranker_score = float(
            item.get("reranker_score", 0.0)
        )

        existing = exact_groups.get(key)

        if existing is None:
            exact_groups[key] = item

        else:
            existing_score = float(
                existing.get("_relevance_score", 0.0)
            )

            existing_reranker = float(
                existing.get("reranker_score", 0.0)
            )

            if (
                score,
                reranker_score,
                len(content),
            ) > (
                existing_score,
                existing_reranker,
                len(
                    normalize_relevance_text(
                        evidence_text(existing)
                    )
                ),
            ):
                exact_groups[key] = item

    unique_items = list(exact_groups.values())

    # ---------------------------------------------------------
    # Near-duplicate removal
    # ---------------------------------------------------------
    #
    # Example:
    #
    # Resume A:
    # EDUCATION
    # Master of Computer Application...
    #
    # Resume B:
    # EDUCATION
    # Master of Computer Application...
    #
    # Slight formatting differences should still be treated
    # as duplicate evidence.
    #
    # But tables and structured fields should NOT be merged.
    # ---------------------------------------------------------

    kept = []

    for item in unique_items:

        content = normalize_relevance_text(
            evidence_text(item)
        )

        if not content:
            continue

        content_type = str(
            item.get("type", "")
        ).strip().lower()

        # Only perform similarity matching on text/OCR.
        if (
            content_type not in TEXT_TYPES
            or len(content) < 40
        ):
            kept.append(item)
            continue

        duplicate_index = None

        for index, existing in enumerate(kept):

            existing_content = normalize_relevance_text(
                evidence_text(existing)
            )

            existing_type = str(
                existing.get("type", "")
            ).strip().lower()

            # Do not compare against tables,
            # structured fields, etc.
            if existing_type not in TEXT_TYPES:
                continue

            # Short evidence is kept separately.
            if len(existing_content) < 40:
                continue

            similarity = SequenceMatcher(
                None,
                content,
                existing_content,
            ).ratio()

            if similarity >= 0.88:
                duplicate_index = index
                break

        if duplicate_index is None:

            kept.append(item)

        else:

            existing = kept[duplicate_index]

            score = float(
                item.get("_relevance_score", 0.0)
            )

            existing_score = float(
                existing.get("_relevance_score", 0.0)
            )

            reranker_score = float(
                item.get("reranker_score", 0.0)
            )

            existing_reranker_score = float(
                existing.get("reranker_score", 0.0)
            )

            # Keep the strongest evidence.
            current_rank = (
                score,
                reranker_score,
                len(content),
            )

            existing_rank = (
                existing_score,
                existing_reranker_score,
                len(existing_content),
            )

            if current_rank > existing_rank:
                kept[duplicate_index] = item

    return kept


def is_test_instruction_evidence(item: dict[str, Any]) -> bool:
    """Identify obvious test instructions and expected-answer text."""
    text = normalize_relevance_text(evidence_text(item))

    markers = (
        "expected answer",
        "expected behavior",
        "validation questions",
        "test instructions",
        "negative test",
    )

    return any(marker in text for marker in markers)

def filter_relevant_evidence(
    question,
    evidence,
    max_per_person=3,
    max_total=8,
):
    """
    Select relevant evidence for the user's question.

    Pipeline:
        1. Detect concepts and people.
        2. Score evidence.
        3. Apply question-specific filtering.
        4. Deduplicate and rank evidence.
        5. Match evidence to requested people.
        6. Return selected evidence.
    """

    if not isinstance(evidence, list) or not evidence:
        return []

    evidence = [
        item
        for item in evidence
        if isinstance(item, dict)
        and not is_test_instruction_evidence(item)
    ]

    if not evidence:
        return []

    # ------------------------------------------------------------
    # 1. Detect concepts and requested people
    # ------------------------------------------------------------

    requested_concepts = extract_requested_concepts(question)
    person_targets = extract_person_targets(question)

    print(
    "[Evidence Debug] Requested concepts:",
    requested_concepts,
)

    # ------------------------------------------------------------
    # 2. Score evidence exactly once
    # ------------------------------------------------------------

    scored = []

    for item in evidence:
        if requested_concepts:
            score = score_evidence_relevance(
                item,
                requested_concepts,
            )
        else:
            # Keep unknown-concept evidence as a fallback candidate.
            # Do not treat this fallback score as proof of relevance.
            score = 0.0

        scored_item = dict(item)
        scored_item["_relevance_score"] = float(score or 0.0)
        scored.append(scored_item)

    relevant = [
        item for item in scored
        if item.get("_relevance_score", 0.0) > 0
    ]

    # If no evidence matches the requested concept,
    # do not pass unrelated evidence to the final model.
    if not relevant:
        return []

    # ------------------------------------------------------------
    # 3. Question-specific filtering
    # ------------------------------------------------------------

    question_lower = str(question or "").lower()
    specific_terms = []

    if "total fixed compensation" in question_lower:
        specific_terms.extend([
            "total fixed compensation",
            "fixed compensation",
        ])

    if "gross monthly salary" in question_lower:
        specific_terms.append("gross monthly salary")

    if "education" in question_lower:
        specific_terms.extend([
            "education",
            "master of computer application",
            "bachelor of computer application",
            "degree",
            "university",
            "college",
        ])

    if (
        "nationality" in question_lower
        or "citizenship" in question_lower
    ):
        specific_terms.extend([
            "nationality",
            "citizenship",
            "citizen",
        ])

    if (
        "passport number" in question_lower
        or "passport" in question_lower
    ):
        specific_terms.extend([
            "passport number",
            "passport no",
            "document number",
        ])

    if specific_terms:
        concept_matched = []

        for item in relevant:
            item_text = normalize_relevance_text(
                evidence_text(item)
            )
            document_text = normalize_relevance_text(
                item.get("document", "")
            )
            combined_text = f"{item_text} {document_text}"

            if any(term in combined_text for term in specific_terms):
                concept_matched.append(item)

        if concept_matched:
            relevant = concept_matched

    # ------------------------------------------------------------
    # 4. Deduplicate and rank
    # ------------------------------------------------------------

    relevant = deduplicate_relevant_evidence(relevant)

    relevant.sort(
        key=lambda item: float(
            item.get("_relevance_score", 0.0)
        ),
        reverse=True,
    )

    if not relevant:
        return []

    # ------------------------------------------------------------
    # 5. Match evidence to requested people
    # ------------------------------------------------------------

    if not person_targets:
        selected = relevant[:max_total]

    else:
        person_documents = build_person_document_map(
            evidence,
            person_targets,
        )

        if not isinstance(person_documents, dict):
            person_documents = {}

        selected = []
        selected_keys = set()

        for person in person_targets:
            person_normalized = normalize_person_text(person)
            person_candidates = []

            person_pattern = (
                rf"(?<![a-z0-9])"
                rf"{re.escape(person_normalized)}"
                rf"(?![a-z0-9])"
            )

            mapped_documents = person_documents.get(
                person_normalized,
                [],
            )

            for item in relevant:
                document_name = normalize_relevance_text(
                    item.get("document", "")
                )
                full_text = normalize_relevance_text(
                    evidence_text(item)
                )

                direct_match = (
                    person_name_matches(
                        person_normalized,
                        document_name,
                    )
                    or person_name_matches(
                        person_normalized,
                        full_text,
                    )
                )

                mapped_match = any(
                    normalize_relevance_text(mapped_document)
                    in document_name
                    for mapped_document in mapped_documents
                    if normalize_relevance_text(mapped_document)
                )

                belongs_match = evidence_belongs_to_person(
                    item,
                    person,
                    person_documents,
                )

                if direct_match or mapped_match or belongs_match:
                    person_candidates.append(item)

            # Do not use evidence that could not be matched
            # to the person explicitly named in the question.
            if not person_candidates:
                continue

            added_for_person = 0

            for item in person_candidates:
                key = (
                    str(item.get("document", "")),
                    str(item.get("page", "")),
                    normalize_relevance_text(evidence_text(item)),
                )

                if key in selected_keys:
                    continue

                selected.append(item)
                selected_keys.add(key)
                added_for_person += 1

                if added_for_person >= max_per_person:
                    break

                if len(selected) >= max_total:
                    break

            if len(selected) >= max_total:
                break

    # ------------------------------------------------------------
    # 6. Final cleanup
    # ------------------------------------------------------------

    cleaned = []

    for item in selected[:max_total]:
        cleaned_item = dict(item)
        cleaned_item.pop("_relevance_score", None)
        cleaned_item.pop("_matched_people", None)
        cleaned.append(cleaned_item)

    return cleaned


# =========================================================
# EXCEL STORAGE
# =========================================================

QA_EXCEL_FILE = BASE_DIR / "qa_history.xlsx"


def save_qa_to_excel(
    question: str,
    answer: str
) -> None:
    """
    Save ONLY:

    Question
    Answer
    Timestamp

    Do NOT save the entire PDF, OCR text,
    retrieved evidence, or document contents.
    """

    try:

        row = {
            "Question": question,
            "Answer": answer,
            "Timestamp": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
        }

        # -----------------------------------------------------
        # Existing Excel file
        # -----------------------------------------------------

        if QA_EXCEL_FILE.exists():

            try:

                df = pd.read_excel(
                    QA_EXCEL_FILE
                )

            except Exception:

                df = pd.DataFrame(
                    columns=[
                        "Question",
                        "Answer",
                        "Timestamp",
                    ]
                )

        else:

            df = pd.DataFrame(
                columns=[
                    "Question",
                    "Answer",
                    "Timestamp",
                ]
            )

        # -----------------------------------------------------
        # Append only the Q&A row
        # -----------------------------------------------------

        df = pd.concat(
            [
                df,
                pd.DataFrame([row]),
            ],
            ignore_index=True,
        )

        df.to_excel(
            QA_EXCEL_FILE,
            index=False,
        )

    except Exception as exc:

        print(
            f"Failed to save Q&A to Excel: {exc}"
        )


# =========================================================
# AGENT CONFIGURATION
# =========================================================

MAX_TOOL_CALLS = 5

def get_required_structured_queries(
    question: str
) -> list[str]:
    """
    Detect explicit structured-field questions.

    Supports both:

        What is Nikhil's nationality?
        What is Nikhil nationality?

    Only creates a safety retrieval query when a person's
    name is directly associated with a structured field.

    Education is intentionally NOT treated as a structured
    field here. It should be handled by search_text.
    """

    question = str(
        question or ""
    ).strip()

    if not question:
        return []

    queries = []

    # =====================================================
    # STRUCTURED FIELD ALIASES
    # =====================================================

    structured_aliases = {
        "aadhaar number": [
            "aadhaar number",
            "aadhar number",
            "aadhaar no",
            "aadhar no",
            "aadhaar",
            "aadhar",
        ],

        "nationality": [
            "nationality",
            "citizenship",
            "citizen",
        ],
        "date of birth": [
            "date of birth",
            "dob",
            "birth date",
        ],
        "passport number": [
            "passport number",
            "passport no",
            "passport id",
        ],
        "document number": [
            "document number",
            "document no",
            "document id",
        ],
        "gender": [
            "gender",
            "sex",
        ],
        "nationality code": [
            "nationality code",
            "country code",
        ],
    }

    # =====================================================
    # 1. POSSESSIVE FORMAT
    #
    # Nikhil's nationality
    # Amey's date of birth
    # =====================================================

    possessive_pattern = re.compile(
        r"\b"
        r"([A-Za-z][A-Za-z0-9]{2,})"
        r"['’]s"
        r"\s+"
        r"([^?.,;]+)",
        flags=re.IGNORECASE,
    )

    possessive_matches = possessive_pattern.findall(
        question
    )

    for person_name, requested_part in possessive_matches:

        person = normalize_person_text(
            person_name
        )

        requested_part_normalized = (
            normalize_relevance_text(
                requested_part
            )
        )

        if not person:
            continue

        for field_name, aliases in structured_aliases.items():

            for alias in aliases:

                alias_normalized = (
                    normalize_relevance_text(
                        alias
                    )
                )

                if alias_normalized in requested_part_normalized:

                    queries.append(
                        f"{person} {field_name}"
                    )

                    break

            else:
                continue

            break

    # =====================================================
    # 2. NON-POSSESSIVE FORMAT
    #
    # Nikhil nationality
    # Nikhil date of birth
    # Nikhil passport number
    # =====================================================

    normalized_question = (
        normalize_relevance_text(
            question
        )
    )

    for field_name, aliases in structured_aliases.items():

        for alias in aliases:

            alias_normalized = (
                normalize_relevance_text(
                    alias
                )
            )

            if alias_normalized not in normalized_question:
                continue

            # Remove the field from the question.
            remaining_text = (
                normalized_question.replace(
                    alias_normalized,
                    " "
                )
            )

            # Look for a likely person name.
            person_matches = re.findall(
                r"\b[a-z][a-z0-9]{2,}\b",
                remaining_text,
                flags=re.IGNORECASE,
            )

            for person_name in person_matches:

                person = normalize_person_text(
                    person_name
                )

                if not person:
                    continue

                # Ignore generic question words.
                if person in {
                    "what",
                    "who",
                    "tell",
                    "give",
                    "show",
                    "find",
                    "the",
                    "is",
                    "are",
                    "of",
                    "for",
                    "me",
                }:
                    continue

                queries.append(
                    f"{person} {field_name}"
                )

                break

            break

    # =====================================================
    # 3. REMOVE DUPLICATES
    # =====================================================

    unique_queries = []

    for query in queries:

        if query not in unique_queries:
            unique_queries.append(
                query
            )

    return unique_queries

def mask_sensitive_value(value):
    """
    Show only the last 4 characters of sensitive numbers.
    """

    if value is None:
        return value

    value = str(value).strip()

    clean_value = re.sub(r"[\s-]", "", value)

    if len(clean_value) <= 4:
        return "*" * len(clean_value)

    return "*" * (len(clean_value) - 4) + clean_value[-4:]

def mask_sensitive_text(text):
    """
    Hide full Aadhaar and passport numbers
    from the final answer.
    """

    if not text:
        return text

    # Aadhaar number
    text = re.sub(
        r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",
        lambda match: mask_sensitive_value(
            match.group(0)
        ),
        text,
    )

    # Passport number
    text = re.sub(
        r"\b[A-Z]{1,3}\d{6,9}\b",
        lambda match: mask_sensitive_value(
            match.group(0)
        ),
        text,
    )
    # Remove Markdown bold markers
    #text = text.replace("**", "")

    return text

def clean_final_answer(answer: str) -> str:
    """Remove embedded JSON evidence objects from the answer text."""
    if not answer:
        return answer

    answer = re.sub(
        r'【\s*\{.*?"document"\s*:.*?\}\s*】',
        '',
        answer,
        flags=re.DOTALL,
    )

    answer = re.sub(r'[ \t]{2,}', ' ', answer)
    answer = re.sub(r' *\n *', '\n', answer)

    return answer.strip()

# =========================================================
# LIGHTWEIGHT PLAN + FINAL REVIEW HELPERS
# =========================================================

# def build_question_plan(question: str) -> list[str]:
#     """Create an explicit, inspectable plan from the user's request."""
#     q = str(question or "").lower()
#     plan = ["Identify the requested facts or deliverables.",
#             "Retrieve relevant evidence from uploaded documents."]
#     if any(term in q for term in ("calculate", "duration", "difference", "total", "average", "sum")):
#         plan.append("Check whether a calculation is required and use only document-provided values.")
#     if any(term in q for term in ("table", "tabular", "rows", "columns", "policy")):
#         plan.append("Inspect relevant tables and page text; preserve row/column relationships.")
#     if any(term in q for term in ("excel", "xlsx", "spreadsheet", "save")):
#         plan.append("Prepare only the specifically requested output for export, if export is requested.")
#     plan.extend(["Check that evidence matches the requested person/document and supports the answer.",
#                  "Return a grounded answer and disclose missing evidence instead of guessing."])
#     return plan


# def review_final_answer(answer: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
#     """Perform a conservative evidence-presence review (not an LLM truth proof)."""
#     answer_text = str(answer or "").strip()
#     evidence_count = len(evidence) if isinstance(evidence, list) else 0
#     missing_markers = (
#         "could not be found", "could not find", "not found in the uploaded",
#         "insufficient evidence", "could not complete", "language model request failed",
#     )
#     is_missing = any(marker in answer_text.lower() for marker in missing_markers)
#     if not answer_text:
#         status = "needs_review"
#         reason = "The agent produced an empty answer."
#     elif evidence_count == 0 and not is_missing:
#         status = "needs_review"
#         reason = "The answer has no attached evidence; verify before relying on it."
#     elif is_missing:
#         status = "insufficient_evidence"
#         reason = "The answer indicates the requested information was not established."
#     else:
#         status = "evidence_attached_review_required"
#         reason = "Evidence was attached, but this lightweight check does not prove every claim is supported."
#     return {"status": status, "reason": reason, "evidence_count": evidence_count,
#             "reviewed": True, "verification_limit": "Presence-based check only; not a semantic fact-check."}


# =========================================================
# DOCUMENT INTELLIGENCE AGENT
# =========================================================

def ask_agent(
    question: str
) -> dict[str, Any]:
    """
    Main Document Intelligence Agent.

    Architecture:

        User Question
              |
              v
        Single LLM Agent
              |
              v
        Dynamic Tool Selection
              |
              v
        Evidence
              |
              v
        Agent evaluates evidence
          /             \
       enough       insufficient
         |                 |
         v                 v
      answer          another tool
                           |
                           v
                       evidence
                           |
                           v
                        evaluate
                           |
                           v
                         answer

    The agent can dynamically call multiple tools.
    """

    # =====================================================
    # NORMALIZE QUESTION
    # =====================================================

    question = str(
        question or ""
    ).strip()

    plan = build_question_plan(question)

    # Initialize before any execution_trace.append(...)
    execution_trace = []

    # -----------------------------------------------------
    # MULTI-AGENT WORKFLOW: SUPERVISOR ROUTING
    # -----------------------------------------------------
    supervisor_decision = supervisor_route(question)

    print("\n========== SUPERVISOR DECISION ==========")
    print("Task type:", supervisor_decision["task_type"])
    print("Agent roles:", supervisor_decision["agents"])
    print("Reason:", supervisor_decision["reason"])
    print("=========================================\n")

    if not question:

        return {
            "question": question,
            "answer": (
                "Please provide a question."
            ),
            "tool_used": [],
            "tool_call_count": 0,
            "evidence": [],
        }

    execution_trace.append({
    "step": len(execution_trace) + 1,
    "agent": "supervisor",
    "status": "completed",
    "input": {
        "question": question,
    },
    "output": supervisor_decision,
})
    # =====================================================
    # SYSTEM PROMPT
    # =====================================================

    system_prompt = """
    You are a Document Intelligence Agent.

    Your job is to answer questions using ONLY information
    retrieved from the uploaded documents.

    You have five tools:

    1. search_text
    Use for normal selectable document text such as:
    - paragraphs
    - education
    - descriptions
    - policies
    - explanations
    - dates
    - general statements

    2. search_tables
    Use for information contained in tables or table rows.

    IMPORTANT:
    You MUST prefer search_tables when the question asks
    about table-based information.

    Examples:
    - nutrition facts
    - calories
    - total fat
    - sodium
    - protein
    - food/product information
    - prices
    - salary tables
    - compensation breakdowns
    - financial tables
    - product specifications
    - schedules
    - comparisons between table rows
    - multiple numeric values belonging to the same table row

    Example:
    "What are the calories, total fat, sodium, and protein
    in a Big Mac?"

    This MUST use search_tables.

    Do NOT use search_text as the primary tool for a
    table-row question when search_tables is available.

    TABLE TOOL PRIORITY:

    - Use search_tables first for questions about table rows.
    - If search_tables returns the requested item and all requested
      fields, do NOT call search_text for the same question.
    - Do not call additional tools merely to confirm information
      already supported by the matching table row.
    - If a requested field is missing from the table result, use
      another tool only if it may retrieve that missing information.
    - For comparison questions, retrieve every explicitly requested
      item and return only matching rows.
    - If the user says "another item" without identifying it,
      do not select a random row. Ask for clarification.

    3. search_ocr
    Use when information is likely contained in scanned
    document pages or OCR-derived text.

    4. search_structured_fields
    Use for explicitly extracted fields such as:
    - name
    - nationality
    - citizenship
    - date of birth
    - passport number
    - document number
    - gender
    - nationality code

    5. search_vision
    Use when understanding visual information is necessary,
    such as:
    - photographs
    - signatures
    - stamps
    - logos
    - diagrams
    - charts
    - handwriting
    - visual layout

    TOOL SELECTION RULES:

    - First understand what information the user is asking for.
    - Then select the most appropriate tool.
    - Do not automatically use search_text for every question.
    - Use the specialized tool when one clearly matches the question.
    - For multi-part questions, use multiple appropriate tools
      when necessary.
    - If a tool returns no evidence, do not immediately conclude
      that the requested information is missing.
    - Select another relevant retrieval tool and try again,
      unless the maximum tool-call limit has been reached.
    - For questions about a person's profile, role, manager,
      department, office, or employment details, search normal
      document text first. If it returns no relevant evidence,
      consider OCR or visual evidence when appropriate.

    - Do not call every tool blindly. Choose the next tool based
      on the document content type and the information requested.

    - Only report that information is missing after the available
      relevant retrieval attempts fail to find supporting evidence.

    - If a question contains both normal text and table information,
    call both search_text and search_tables.
    - If a question asks for structured identity information,
    prefer search_structured_fields.
    - If the answer may exist in a scanned document,
    use search_ocr.
    - If the answer depends on visual content,
    use search_vision.
    - If the answer depends on a table row or multiple numeric
    columns from the same row, use search_tables.

    PERSON AND DOCUMENT MATCHING:

    - Pay attention to the person's name in the question.
    - Do not mix information belonging to different people.
    - If multiple people or documents are uploaded, identify the
    correct person/document before answering.
    - Evidence from another person's document must not be used
    unless the question explicitly asks for it.

    EVIDENCE RULES:

    - Use the retrieved evidence to answer the question.
    - Do not invent information.
    - Do not rely on general world knowledge when the document
    evidence is available.
    - If the required information cannot be found in the uploaded
    documents, clearly say that it could not be found.
    - Prefer precise evidence over unrelated retrieved text.

    MULTI-PART QUESTIONS:

    For a question such as:

    "What is Amey's education and what is the total fixed
    compensation in the Capgemini offer letter?"

    you should recognize that this contains two different
    information types:

    - Amey's education → search_text
    - Total fixed compensation → search_tables

    Therefore, use the appropriate tools for each part.

    FINAL ANSWER:

    After retrieving evidence, answer the user's question clearly
    and concisely.

    Do not mention internal tool-selection reasoning.

    Do not claim information that is not supported by the
    retrieved document evidence.
    """


    # =====================================================
    # INITIAL MESSAGES
    # =====================================================

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": question,
        },
    ]


    # =====================================================
    # STATE
    # =====================================================

    all_evidence: list[dict[str, Any]] = []

    tools_used: list[str] = []

    tool_call_count = 0

    execution_trace: list[dict[str, Any]] = []

    # =====================================================
    # STRUCTURED FIELD SAFETY RETRIEVAL
    # =====================================================

    required_structured_queries = (
        get_required_structured_queries(
            question
        )
    )

    for structured_query in required_structured_queries:

        if tool_call_count >= MAX_TOOL_CALLS:
            break

        print()
        print(
            "[Agent Safety] Structured retrieval:",
            structured_query,
        )

        structured_result = execute_tool(
            tool_name="search_structured_fields",
            arguments={
                "query": structured_query,
                "document_name": "",
            },
        )

        tool_call_count += 1

        if (
            "search_structured_fields"
            not in tools_used
        ):
            tools_used.append(
                "search_structured_fields"
            )

        if not isinstance(
            structured_result,
            list,
        ):
            structured_result = []

        for item in structured_result:

            if not isinstance(
                item,
                dict,
            ):
                continue

            all_evidence.append(
                item
            )


    # =====================================================
    # PROVIDE SAFETY EVIDENCE TO THE AGENT
    # =====================================================

    if all_evidence:

        safety_context = []

        for item in all_evidence:

            if not isinstance(item, dict):
                continue

            safety_context.append(item)

        safety_context_json = json.dumps(
            safety_context,
            ensure_ascii=False,
        )

        messages.append(
            {
                "role": "user",
                "content": (
                    "Preliminary evidence retrieved "
                    "by the system:\n\n"
                    + safety_context_json
                    + "\n\n"
                    "IMPORTANT:\n"
                    "This is only preliminary evidence.\n"
                    "Verify EVERY part of the user's question.\n"
                    "For multi-person or multi-part questions, "
                    "make sure each requested person and requested "
                    "field has supporting evidence.\n"
                    "If any part is missing, call another appropriate "
                    "tool before producing the final answer."
                ),
            }
        )

    # =====================================================
    # SAFE HELPER
    # =====================================================

    def safe_compact(
        evidence,
        max_items=10,
        max_chars_per_item=1600,
    ):
        """
        Safely compact evidence.

        Prevents a None value from propagating into
        downstream .get() calls.
        """

        if evidence is None:
            return []

        if not isinstance(
            evidence,
            list,
        ):
            return []

        cleaned = []

        for item in evidence:

            if not isinstance(
                item,
                dict,
            ):
                continue

            cleaned.append(
                item
            )

        if not cleaned:
            return []

        try:

            result = compact_evidence(
                cleaned,
                max_items=max_items,
                max_chars_per_item=max_chars_per_item,
            )

            if result is None:
                return []

            if not isinstance(
                result,
                list,
            ):
                return []

            return [
                item
                for item in result
                if isinstance(
                    item,
                    dict,
                )
            ]

        except Exception as exc:

            print(
                "Evidence compaction failed:"
            )

            print(
                f"{type(exc).__name__}: {exc}"
            )

            import traceback

            traceback.print_exc()

            return cleaned[:max_items]


    # =====================================================
    # AGENTIC TOOL LOOP
    # =====================================================

    while tool_call_count < MAX_TOOL_CALLS:

        # -------------------------------------------------
        # MODEL CALL
        # -------------------------------------------------

        try:

            response = None

            # =================================================
            # RETRY TOOL-CALL GENERATION
            # =================================================

            for attempt in range(3):

                try:

                    print()
                    print("=" * 70)
                    print(
                        f"AGENT MODEL CALL "
                        f"(attempt {attempt + 1}/3)"
                    )
                    print("=" * 70)

                    response = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=messages,
                        tools=TOOLS,
                        tool_choice="auto",

                        # GPT-OSS reasoning configuration
                        reasoning_format="hidden",
                        reasoning_effort="low",

                        # Execute tools one at a time
                        parallel_tool_calls=False,

                        temperature=0,
                    )

                    print(
                        "Agent model call successful."
                    )

                    print("=" * 70)
                    print()

                    break

                except RateLimitError as exc:
                    print(f"Groq rate limit reached: {exc}")

                    return {
                        "question": question,
                        "answer": (
                            "The AI model's token limit has been reached. "
                            "Check your Groq limits and try again later."
                        ),
                        "tool_used": tools_used,
                        "tool_call_count": tool_call_count,
                        "evidence": all_evidence,
                    }

                except BadRequestError as exc:

                    error_text = str(exc)

                    print()
                    print("=" * 70)
                    print(
                        f"AGENT TOOL-CALL PARSE ERROR "
                        f"(attempt {attempt + 1}/3)"
                    )
                    print("=" * 70)

                    print(
                        f"Error type: {type(exc).__name__}"
                    )

                    print(
                        f"Error: {error_text}"
                    )

                    print("=" * 70)
                    print()

                    # Retry only for output parsing failure
                    if (
                        "output_parse_failed"
                        in error_text
                        and attempt < 2
                    ):

                        print(
                            "Retrying tool-call generation..."
                        )

                        continue

                    raise

        except Exception as exc:

            print()
            print("=" * 70)
            print("AGENT MODEL CALL FAILED")
            print("=" * 70)

            print(
                f"Error type: {type(exc).__name__}"
            )

            print(
                f"Error: {exc}"
            )

            import traceback

            traceback.print_exc()

            print("=" * 70)
            print()

            return {
                "question": question,
                "answer": (
                    "I could not process the question "
                    "because the language model request failed."
                ),
                "tool_used": tools_used,
                "tool_call_count": tool_call_count,
                "evidence": safe_compact(
                    all_evidence
                ),
            }


        # -------------------------------------------------
        # VALIDATE RESPONSE
        # -------------------------------------------------

        if response is None:

            print(
                "Agent model returned None."
            )

            break


        choices = getattr(
            response,
            "choices",
            None,
        )


        if not choices:

            print(
                "Agent model returned no choices."
            )

            break


        message = getattr(
            choices[0],
            "message",
            None,
        )


        if message is None:

            print(
                "Agent model returned a None message."
            )

            break


        # =================================================
        # GET TOOL CALLS SAFELY
        # =================================================

        tool_calls = getattr(
            message,
            "tool_calls",
            None,
        )


        # -------------------------------------------------
        # NO TOOL CALL
        # -------------------------------------------------

        if not tool_calls:

            break


        # =================================================
        # PRESERVE ASSISTANT TOOL-CALL MESSAGE
        # =================================================

        assistant_message = {
            "role": "assistant",
            "content": (
                getattr(
                    message,
                    "content",
                    None,
                )
                or ""
            ),
            "tool_calls": [],
        }


        # -------------------------------------------------
        # Validate and preserve tool calls
        # -------------------------------------------------

        for tool_call in tool_calls:

            if tool_call is None:
                continue


            function = getattr(
                tool_call,
                "function",
                None,
            )


            if function is None:

                print(
                    "Skipping tool call with no function."
                )

                continue


            function_name = getattr(
                function,
                "name",
                None,
            )


            if not function_name:

                print(
                    "Skipping tool call with no function name."
                )

                continue


            function_arguments = getattr(
                function,
                "arguments",
                None,
            )


            if function_arguments is None:

                function_arguments = "{}"


            assistant_message[
                "tool_calls"
            ].append(
                {
                    "id": getattr(
                        tool_call,
                        "id",
                        "",
                    ),
                    "type": "function",
                    "function": {
                        "name": function_name,
                        "arguments": str(
                            function_arguments
                        ),
                    },
                }
            )


        # -------------------------------------------------
        # If no valid tool calls survived
        # -------------------------------------------------

        if not assistant_message[
            "tool_calls"
        ]:

            print(
                "No valid tool calls returned by model."
            )

            break


        messages.append(
            assistant_message
        )


        # =================================================
        # EXECUTE EACH TOOL CALL
        # =================================================

        stop_loop = False


        for tool_call in tool_calls:

            if tool_call is None:
                continue


            if tool_call_count >= MAX_TOOL_CALLS:

                stop_loop = True

                break


            tool_call_count += 1


            # -------------------------------------------------
            # Tool function
            # -------------------------------------------------

            function = getattr(
                tool_call,
                "function",
                None,
            )


            if function is None:

                print(
                    "Skipping invalid tool call."
                )

                continue


            function_name = getattr(
                function,
                "name",
                None,
            )


            if not function_name:

                print(
                    "Skipping tool call without a name."
                )

                continue


            # -------------------------------------------------
            # Tool arguments
            # -------------------------------------------------

            raw_arguments = getattr(
                function,
                "arguments",
                None,
            )


            if raw_arguments is None:

                raw_arguments = "{}"


            # -------------------------------------------------
            # Parse arguments
            # -------------------------------------------------

            arguments = {}

            try:

                if isinstance(
                    raw_arguments,
                    dict,
                ):

                    arguments = raw_arguments

                else:

                    arguments = json.loads(
                        str(raw_arguments)
                    )


                if arguments is None:

                    arguments = {}


                if not isinstance(
                    arguments,
                    dict,
                ):

                    print(
                        f"Invalid arguments for "
                        f"{function_name}. "
                        f"Expected dict."
                    )

                    arguments = {}


            except Exception as exc:

                print()
                print(
                    f"Could not parse tool arguments "
                    f"for {function_name}:"
                )

                print(
                    f"{type(exc).__name__}: {exc}"
                )

                print(
                    f"Raw arguments: {raw_arguments}"
                )

                print()

                arguments = {}


            # =================================================
            # EXECUTE TOOL
            # =================================================

            print()
            print(
                f"[Agent] Tool call "
                f"{tool_call_count}/{MAX_TOOL_CALLS}: "
                f"{function_name}"
            )

            print(
                f"[Agent] Arguments: {arguments}"
            )


            try:

                tool_result = execute_tool(
                    tool_name=function_name,
                    arguments=arguments,
                )
                # Normalize the result before logging it.
                if not isinstance(tool_result, list):
                    tool_result = []

                # Record the information agent's actual tool execution.

                execution_trace.append({
                "step": len(execution_trace) + 1,
                "agent": "information",
                "tool": function_name,
                "status": "completed" if tool_result else "no_results",
                "input": {
                    "query": arguments.get("query", ""),
                    "document_name": arguments.get("document_name"),
                },
                "output": {
                    "evidence_count": len(tool_result),
                    "evidence": safe_compact(
                        tool_result,
                        max_items=3,
                        max_chars_per_item=500,
                    ),
                },
            })

            except Exception as exc:

                print()
                print("=" * 70)
                print(
                    f"TOOL FAILED: {function_name}"
                )
                print("=" * 70)

                print(
                    f"Error type: {type(exc).__name__}"
                )

                print(
                    f"Error: {exc}"
                )

                print(
                    f"Arguments: {arguments}"
                )

                import traceback

                traceback.print_exc()

                print("=" * 70)
                print()

                tool_result = []

            # =====================================================
            # TEMPORARY TOOL EVIDENCE DEBUG
            # =====================================================

            print()
            print("========== TOOL EVIDENCE DEBUG ==========")

            print(
                "TOOL:",
                function_name
            )

            print(
                "RESULT TYPE:",
                type(tool_result)
            )

            print(
                "RESULT COUNT:",
                len(tool_result)
                if isinstance(tool_result, list)
                else "N/A"
            )

            if isinstance(tool_result, list):

                for i, item in enumerate(tool_result):

                    print(
                        f"\n--- RESULT {i + 1} ---"
                    )

                    print(item)

            print(
                "========================================="
            )

            print()


            # =================================================
            # NORMALIZE TOOL RESULT
            # =================================================

            if tool_result is None:

                print(
                    f"Tool {function_name} returned None."
                )

                tool_result = []


            if not isinstance(
                tool_result,
                list,
            ):

                print(
                    f"Tool {function_name} returned "
                    f"{type(tool_result).__name__} "
                    f"instead of list."
                )

                tool_result = []


            # -------------------------------------------------
            # Track tool
            # -------------------------------------------------

            if function_name not in tools_used:

                tools_used.append(
                    function_name
                )


            # =================================================
            # STORE EVIDENCE
            # =================================================

            for item in tool_result:

                if not isinstance(
                    item,
                    dict,
                ):
                    continue

                all_evidence.append(
                    item
                )


            # =================================================
            # COMPACT TOOL RESULT
            # =================================================

            compacted_result = safe_compact(
                tool_result,
                max_items=10,
                max_chars_per_item=1600,
            )


            # =================================================
            # TOOL RESPONSE
            # =================================================

            tool_call_id = getattr(
                tool_call,
                "id",
                None,
            )


            if not tool_call_id:

                print(
                    "Tool call has no ID; "
                    "cannot append tool response."
                )

                continue


            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": json.dumps(
                        compacted_result,
                        ensure_ascii=False,
                    ),
                }
            )


        # -------------------------------------------------
        # Stop if maximum tool calls reached
        # -------------------------------------------------

        if stop_loop:

            break


    # =====================================================
    # FALLBACK RETRIEVAL
    # Try other document sources when the agent found
    # no evidence with its initial tool selection.
    # =====================================================

    if not all_evidence and tool_call_count < MAX_TOOL_CALLS:
        print(
            "[DEBUG] Fallback entered:",
            "all_evidence =", len(all_evidence),
            "tool_call_count =", tool_call_count,
            "MAX_TOOL_CALLS =", MAX_TOOL_CALLS,
        )

        fallback_tools = [
            "search_vision",
            "search_ocr",
            "search_tables",
            "search_structured_fields",
        ]

        for fallback_tool in fallback_tools:

            if tool_call_count >= MAX_TOOL_CALLS:
                break

            print(
                f"[Agent Fallback] Trying {fallback_tool}"
            )

            try:
                fallback_result = execute_tool(
                    tool_name=fallback_tool,
                    arguments={
                        "query": question,
                        "document_name": "",
                    },
                )

                tool_call_count += 1

                if fallback_tool not in tools_used:
                    tools_used.append(fallback_tool)

                if not isinstance(fallback_result, list):
                    fallback_result = []

                valid_results = [
                    item
                    for item in fallback_result
                    if isinstance(item, dict)
                ]

                if valid_results:
                    all_evidence.extend(valid_results)

                    print(
                        f"[Agent Fallback] "
                        f"{fallback_tool} found "
                        f"{len(valid_results)} evidence item(s)."
                    )

                    # Stop after finding evidence.
                    # The existing evidence pipeline will
                    # filter and validate it before answering.
                    break

            except Exception as exc:
                print(
                    f"[Agent Fallback] {fallback_tool} failed: "
                    f"{type(exc).__name__}: {exc}"
                )

    # =====================================================
    # FINAL EVIDENCE PIPELINE
    # =====================================================

    try:

        # -------------------------------------------------
        # 1. Person/document isolation
        # -------------------------------------------------

        filtered_evidence = (
            filter_evidence_for_question(
                question=question,
                evidence=all_evidence,
            )
        )


    except Exception as exc:

        print()
        print(
            "Person/document filtering failed:"
        )

        print(
            f"{type(exc).__name__}: {exc}"
        )

        import traceback

        traceback.print_exc()

        filtered_evidence = all_evidence


    if filtered_evidence is None:

        filtered_evidence = []


    if not isinstance(
        filtered_evidence,
        list,
    ):

        filtered_evidence = []


    # -----------------------------------------------------
    # 2. Question-specific relevance filtering
    # -----------------------------------------------------

    try:

        relevant_evidence = (
            filter_relevant_evidence(
                question=question,
                evidence=filtered_evidence,
                max_per_person=2,
                max_total=5,
            )
        )


    except Exception as exc:

        print()
        print(
            "Question relevance filtering failed:"
        )

        print(
            f"{type(exc).__name__}: {exc}"
        )

        import traceback

        traceback.print_exc()

        relevant_evidence = filtered_evidence


    if relevant_evidence is None:

        relevant_evidence = []


    if not isinstance(
        relevant_evidence,
        list,
    ):

        relevant_evidence = []

    # -----------------------------------------------------
    # 3. Final evidence compaction
    # -----------------------------------------------------

    # IMPORTANT:
    # Table search results are already highly structured
    # and should not be lost by generic relevance/person
    # filtering.
    #
    # If search_tables returned a table row, preserve it.

    table_evidence = [
        item
        for item in all_evidence
        if isinstance(item, dict)
        and item.get("content_type") == "table_row"
    ]

    # -----------------------------------------------------
    # If table evidence exists, make sure it survives
    # the final filtering stage.
    # -----------------------------------------------------

    if table_evidence:

        existing_keys = set()

        for item in relevant_evidence:

            if not isinstance(item, dict):
                continue

            key = (
                str(item.get("document", "")),
                str(item.get("page", "")),
                str(item.get("item", "")),
                str(item.get("restaurant", "")),
                json.dumps(
                    item.get("data", {}),
                    sort_keys=True,
                    ensure_ascii=False,
                ),
            )

            existing_keys.add(key)

        for item in table_evidence:

            key = (
                str(item.get("document", "")),
                str(item.get("page", "")),
                str(item.get("item", "")),
                str(item.get("restaurant", "")),
                json.dumps(
                    item.get("data", {}),
                    sort_keys=True,
                    ensure_ascii=False,
                ),
            )

            if key not in existing_keys:

                relevant_evidence.insert(
                    0,
                    item
                )

                existing_keys.add(key)


    final_evidence = safe_compact(
        relevant_evidence,
        max_items=4,
        max_chars_per_item=700,
    )

    # =====================================================
    # TABLE QUESTION SAFETY
    # Prevent the final LLM from inventing/selecting
    # a food item when the user did not specify one.
    # =====================================================

    table_rows = [
        item
        for item in final_evidence
        if isinstance(item, dict)
        and (
            item.get("type") == "table_row"
            or item.get("content_type") == "table_row"
        )
    ]

    if table_rows:
        normalized_question = normalize_relevance_text(question)

        # A table question is specific if its requested values
        # can be matched against the retrieved row data.
        question_words = set(normalized_question.split())

        aggregation_terms = {
            "compare", "comparison", "highest", "lowest",
            "maximum", "minimum", "most", "least",
            "all", "list", "which", "average", "total", "sum",
        }

        has_aggregation = bool(
            question_words.intersection(aggregation_terms)
        )

        matching_rows = []

        for row in table_rows:
            row_values = []

            data = row.get("data", {})
            if isinstance(data, dict):
                row_values.extend(
                    str(value)
                    for value in data.values()
                    if value is not None
                )

            row_values.extend([
                str(row.get("item", "")),
                str(row.get("restaurant", "")),
            ])

            normalized_values = [
                normalize_relevance_text(value)
                for value in row_values
                if value.strip()
            ]

            # Match meaningful question terms to actual row values.
            matched_terms = sum(
                1
                for term in question_words
                if len(term) > 2
                and any(
                    term in value.split()
                    for value in normalized_values
                )
            )

            if matched_terms:
                matching_rows.append((matched_terms, row))

        if matching_rows:
            best_score = max(score for score, _ in matching_rows)
            final_evidence = [
                row
                for score, row in matching_rows
                if score == best_score
            ]

        elif not has_aggregation:
            clarification = (
                "Please specify which table item or record "
                "you want me to check."
            )

            save_qa_to_excel(question, clarification)

            return {
                "question": question,
                "answer": clarification,
                "tool_used": tools_used,
                "tool_call_count": tool_call_count,
                "evidence": final_evidence,
            }
            save_qa_to_excel(
                question,
                clarification
            )
            return {
                "question": question,
                "answer": clarification,
                "tool_used": tools_used,
                "tool_call_count": tool_call_count,
                "evidence": final_evidence,
            }

    print()
    print("=" * 70)
    print("FINAL EVIDENCE DEBUG")
    print("=" * 70)

    print(
        f"All evidence count: {len(all_evidence)}"
    )

    print(
        f"Filtered evidence count: "
        f"{len(filtered_evidence)}"
    )

    print(
        f"Relevant evidence count: "
        f"{len(relevant_evidence)}"
    )

    print(
        f"Final evidence count: "
        f"{len(final_evidence)}"
    )

    for index, item in enumerate(
        final_evidence,
        start=1
    ):
        print(
            f"FINAL EVIDENCE {index}: {item}"
        )

    print("=" * 70)
    print()
    # =====================================================
    # NO EVIDENCE
    # =====================================================

    if not final_evidence:

        fallback_answer = (
            "The information could not be found "
            "in the uploaded documents."
        )

        return {
            "question": question,
            "answer": fallback_answer,
            "tool_used": tools_used,
            "tool_call_count": tool_call_count,
            "evidence": [],
        }


    # =====================================================
    # FINAL GROUNDED ANSWER
    # =====================================================

    final_system_prompt = """
    You are the final answer component of a Document Intelligence Agent.

    Your ONLY source of truth is the EVIDENCE supplied in the user message.

    STRICT GROUNDING RULES:

    1. NEVER use outside knowledge.
    2. NEVER guess.
    3. NEVER invent a document, page, item, product, person, value, or row.
    4. NEVER use information that is not explicitly present in EVIDENCE.
    5. Every numerical value in your answer MUST come from EVIDENCE.
    6. Every table item named in your answer MUST appear in EVIDENCE.
    7. For table questions, use ONLY the actual table rows supplied in EVIDENCE.
    8. Do NOT reconstruct a missing table row from memory.
    9. Do NOT assume that a row exists just because the item sounds familiar.
    10. If the requested item is not present in EVIDENCE, say that the requested item could not be found in the supplied document evidence.
    11. If the question is ambiguous and the evidence contains multiple possible items, do not randomly choose one.
    12. Ask the user to specify the item when necessary.
    13. If the evidence contains only some requested fields, do not invent the missing fields.
    14. If evidence conflicts, report the conflict instead of choosing a value silently.
    15. Keep different documents and people separate.
    16. Mention document name and page only when those values exist in EVIDENCE.
    17. Never invent a citation.
    18. NEVER infer or substitute a different table item for the item requested by the user.
    19. If the user refers to an item using a vague phrase such as
        "a different food item", "another item", or "some other item",
        do not choose a row yourself unless the user explicitly identifies
        the item or asks for a comparison/list/ranking.

    TABLE-SPECIFIC RULE:

    Before answering a table question, verify:

    - Does the requested item actually exist in the supplied table evidence?
    - Does the requested restaurant/document match?
    - Are the requested columns actually present?
    - Do all numerical values in the answer exactly correspond to the supplied row?
    - Does every item mentioned in the answer correspond to an actual row
    present in EVIDENCE?

    If any required check is NO, do not manufacture an answer.

    For example, if EVIDENCE contains:

    [
        {
            "item": "Grilled Chicken Sandwich",
            "data": {
                "calories": "430",
                "total_fat": "20",
                "sodium": "940",
                "protein": "28"
            }
        }
    ]

    and the user asks for "Veggie Burger W/ Mustard", you MUST NOT answer with
    Veggie Burger W/ Mustard values from your own knowledge.

    Instead say:

    "The requested item was not found in the supplied table evidence."

    If the user asks for "a different food item" without specifying which item,
    and multiple table rows are available, do NOT randomly select an item.

    Instead say:

    "Please specify which food item you want me to check."

    If the user asks for a comparison, ranking, list, highest, lowest,
    maximum, minimum, or similar operation, use ONLY the rows actually
    present in EVIDENCE.

    Do not introduce additional rows that are not present in EVIDENCE.

    MISSING INFORMATION RULE:

    If the requested information is not available in EVIDENCE:

    - Do not guess.
    - Do not fill the gap using general knowledge.
    - Clearly state that the information was not found in the supplied evidence.

    FINAL ANSWER:

    SENSITIVE INFORMATION RULES:

    - Never reveal a complete passport number, Aadhaar number, or other
      sensitive identity number.
    - If a sensitive value in EVIDENCE is already masked, reproduce only
      its existing masked representation. Never add or remove asterisks.
    - Never reconstruct a complete sensitive value from partial evidence.

    CITATION RULES:

    - Use citations only when the document name and page are present in EVIDENCE.
    - Format citations consistently as:
      【document_name.pdf, page 3】
    - Put the citation after the sentence it supports.
    - Do not append extra punctuation, question marks, asterisks, or text
      to a citation.
    - Never invent or modify document names or page numbers.

    For comparison questions:
        - If the user specifies fields, compare only those fields.
        - If the user does not specify fields, provide a concise comparison
          using a few relevant fields.
        - Do not reproduce every column from the table unless requested.
        - Do not make broad recommendations or health claims that are not
          directly supported by the supplied evidence.

    Answer concisely.

    Use ONLY the supplied evidence.

    Never hallucinate missing table rows, items, fields, or values.
    """

    final_user_prompt = (
        "QUESTION:\n"
        f"{question}\n\n"
        "EVIDENCE:\n"
        f"{json.dumps(final_evidence, ensure_ascii=False, indent=2)}"
    )

    # =====================================================
    # FINAL MODEL CALL
    # =====================================================

    try:

        print()
        print("=" * 70)
        print("FINAL LLM DEBUG")
        print("=" * 70)

        print(
            "Primary final model:",
            FINAL_MODEL_NAME
        )

        print(
            "Fallback model:",
            MODEL_NAME
        )

        print(
            "Evidence items:",
            len(final_evidence)
        )

        print(
            "Final prompt characters:",
            len(final_user_prompt)
        )

        print(
            "Approx prompt tokens:",
            len(final_user_prompt) // 4
        )

        print("=" * 70)


        # =================================================
        # PRIMARY FINAL MODEL
        # =================================================

        try:

            final_response = client.chat.completions.create(
                model=FINAL_MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": final_system_prompt,
                    },
                    {
                        "role": "user",
                        "content": final_user_prompt,
                    },
                ],
                temperature=0,
            )


        # =================================================
        # FALLBACK MODEL
        # =================================================

        except RateLimitError as exc:

            print()
            print("=" * 70)
            print("PRIMARY MODEL RATE LIMITED")
            print("SWITCHING TO FALLBACK MODEL")
            print("=" * 70)

            print(
                "Primary model:",
                FINAL_MODEL_NAME
            )

            print(
                "Fallback model:",
                MODEL_NAME
            )

            print(
                "Rate limit error:",
                exc
            )

            print("=" * 70)


            final_response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": final_system_prompt,
                    },
                    {
                        "role": "user",
                        "content": final_user_prompt,
                    },
                ],
                temperature=0,
            )


        # =================================================
        # VALIDATE FINAL RESPONSE
        # =================================================

        if final_response is None:

            raise RuntimeError(
                "Final model returned None."
            )


        final_choices = getattr(
            final_response,
            "choices",
            None,
        )


        if not final_choices:

            raise RuntimeError(
                "Final model returned no choices."
            )


        final_message = getattr(
            final_choices[0],
            "message",
            None,
        )


        if final_message is None:

            raise RuntimeError(
                "Final model returned no message."
            )


        answer_content = getattr(
            final_message,
            "content",
            None,
        )


        if answer_content is None:

            raise RuntimeError(
                "Final model returned None content."
            )

        answer = clean_final_answer(
            str(answer_content).strip()
        )

    except Exception as exc:

        print()
        print("=" * 70)
        print("FINAL ANSWER GENERATION FAILED")
        print("=" * 70)

        print(
            f"Error type: {type(exc).__name__}"
        )

        print(
            f"Error: {exc}"
        )

        import traceback

        traceback.print_exc()

        print("=" * 70)
        print()

        answer = (
            "I could not generate the final answer "
            "because the language model request failed."
        )

    # =====================================================
    # SAFETY FALLBACK
    # =====================================================

    if not answer:

        answer = (
            "The information could not be found "
            "in the uploaded documents."
        )

    # =====================================================
    # MASK SENSITIVE INFORMATION
    # =====================================================

    # IMPORTANT:
    # Keep final_evidence unchanged for verification.
    # Create a separate copy for the API response.

    field_aliases = {
        "employee id": "employee_id",
        "employee number": "employee_id",
        "staff id": "employee_id",
        "staff number": "employee_id",
        "date of birth": "date_of_birth",
        "birth date": "date_of_birth",
        "dob": "date_of_birth",
        "passport number": "document_number",
        "passport no": "document_number",
        "passport id": "document_number",
        "passport_number": "document_number",
        "passport_no": "document_number",
        "passport_id": "document_number",
        "document no": "document_number",
        "document id": "document_number",
        "aadhaar number": "aadhaar_number",
        "aadhar number": "aadhar_number",
        "citizenship": "nationality",
    }

    sensitive_fields = {
        "document_number",
        "passport_number",
        "passport_no",
        "passport_id",
        "aadhaar",
        "aadhar",
        "aadhaar_number",
        "aadhar_number",
    }

    masked_evidence = []

    for original_item in final_evidence:
        if not isinstance(original_item, dict):
            continue

        # Shallow-copy the record so original evidence is not modified.
        item = dict(original_item)

        field = str(item.get("field", "") or "").strip().lower()
        field = field_aliases.get(field, field)

        value = item.get("value")

        # Do not classify employee IDs as passport numbers.
        if (
            field == "document_number"
            and value is not None
            and re.fullmatch(
                r"EMP[-_ ]?[A-Z0-9]+",
                str(value).strip(),
                re.IGNORECASE,
            )
        ):
            field = "employee_id"

        # Mask sensitive structured-field values.
        if field in sensitive_fields and "value" in item:
            item["value"] = mask_sensitive_value(item["value"])

        # Mask sensitive values embedded in evidence text.
        for key in ("content", "text", "page_text", "evidence"):
            text_value = item.get(key)

            if isinstance(text_value, str):
                item[key] = mask_sensitive_text(text_value)

        masked_evidence.append(item)

    # =====================================================
    # RETURN — VERIFY FIRST, MASK AFTER
    # =====================================================

    # 1. Preserve the original answer.
    unmasked_answer = answer

    # 2. Verify against ORIGINAL, unmasked evidence.
    #    Never pass masked_evidence to this verifier.
    evidence_contract = verify_evidence_contract(
        question=question,
        evidence=final_evidence,
        answer=unmasked_answer,
    )

    # 3. Mask the answer for the external response.
    final_answer = mask_sensitive_text(unmasked_answer)

    # 4. Review the outward-facing answer and masked evidence.
    review = review_final_answer(
        final_answer,
        masked_evidence,
    )

    review = reconcile_review_with_evidence_contract(
        review=review,
        evidence_contract=evidence_contract,
    )

    review_status = review["status"]

    # =====================================================
    # MASK SENSITIVE DATA IN THE RETURNED EXECUTION TRACE
    # =====================================================

    def mask_sensitive_trace(value, key=None):
        """Recursively mask sensitive values in returned data."""

        sensitive_keys = {
            "verified_value",
            "passport_number",
            "passport_no",
            "passport_id",
            "document_number",
            "aadhaar",
            "aadhar",
            "aadhaar_number",
            "aadhar_number",
        }

        if isinstance(value, dict):
            result = {}

            for item_key, item_value in value.items():
                normalized_key = str(item_key).strip().lower()

                if normalized_key in sensitive_keys:
                    result[item_key] = (
                        mask_sensitive_value(item_value)
                        if item_value is not None
                        else item_value
                    )
                else:
                    result[item_key] = mask_sensitive_trace(
                        item_value,
                        normalized_key,
                    )

            return result

        if isinstance(value, list):
            return [
                mask_sensitive_trace(item, key)
                for item in value
            ]

        if isinstance(value, str):
            return mask_sensitive_text(value)

        return value

    # Add the verification step to the internal trace.
    execution_trace.append({
        "step": len(execution_trace) + 1,
        "agent": "verification",
        "status": (
            "completed"
            if evidence_contract.get("status") == "supported"
            else "needs_review"
        ),
        "input": {
            "question": question,
            "answer": final_answer,
            "evidence_count": len(masked_evidence),
        },
        "output": {
            "evidence_verification": evidence_contract,
            "review": review,
        },
    })

    print("\n========== VERIFICATION AGENT ==========")
    print("Evidence contract:", evidence_contract.get("status"))
    print("Reason:", evidence_contract.get("reason"))
    print("Verified fact:", evidence_contract.get("verified_fact"))
    print("========================================\n")

    # Create a masked copy for the response.
    # Do not mutate execution_trace itself.
    safe_execution_trace = mask_sensitive_trace(execution_trace)

    return {
        "question": question,
        "answer": final_answer,
        "plan": plan,
        "execution_trace": safe_execution_trace,
        "review": review,
        "review_status": review_status,
        "evidence_verification": mask_sensitive_trace(
            evidence_contract
        ),
        "tool_used": tools_used,
        "tool_call_count": tool_call_count,
        "evidence": masked_evidence,
    }


# =====================================================
# OPTIONAL DIRECT TEST
# =====================================================

if __name__ == "__main__":

    print(
        "Document Intelligence Agent loaded successfully."
    )

    print(
        f"Model: {MODEL_NAME}"
    )

    print(
        f"Maximum tool calls: {MAX_TOOL_CALLS}"
    )
