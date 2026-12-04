from pathlib import Path
from typing import Any
import base64
import hashlib
import json
import os
import re

import fitz  # PyMuPDF
import pdfplumber
import pytesseract

from PIL import (
    Image,
    ImageEnhance,
    ImageFilter,
    ImageOps,
)

from docx import Document
from dotenv import load_dotenv
from groq import Groq


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".jpg",
    ".jpeg",
    ".png",
}

DATA_DIR = Path("data")
DOCUMENT_STORE = DATA_DIR / "documents.json"

DATA_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# GROQ VISION CONFIGURATION
# ============================================================

GROQ_API_KEY = os.getenv(
    "GROQ_API_KEY"
)

ENABLE_VISION_FALLBACK = (
    os.getenv(
        "ENABLE_VISION_FALLBACK",
        "true"
    ).lower()
    == "true"
)
MAX_VISUAL_PAGES_PER_PDF = 10
MIN_VECTOR_DRAWINGS_FOR_VISION = 8

GROQ_VISION_MODEL = os.getenv(
    "GROQ_VISION_MODEL",
    "qwen/qwen3.8-27b"
)


if GROQ_API_KEY:
    vision_client = Groq(
        api_key=GROQ_API_KEY
    )
else:
    vision_client = None


# ============================================================
# TESSERACT CONFIGURATION
# ============================================================

TESSERACT_CMD = os.getenv("TESSERACT_CMD")

if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

# ============================================================
# COMMON COUNTRY / PASSPORT CODES
# ============================================================

COUNTRY_CODES = {
    "IND": "Indian",
    "GBR": "British",
    "USA": "American",
    "CAN": "Canadian",
    "AUS": "Australian",
    "NZL": "New Zealander",
    "FRA": "French",
    "DEU": "German",
    "ITA": "Italian",
    "ESP": "Spanish",
    "PRT": "Portuguese",
    "NLD": "Dutch",
    "BEL": "Belgian",
    "CHE": "Swiss",
    "AUT": "Austrian",
    "IRL": "Irish",
    "JPN": "Japanese",
    "CHN": "Chinese",
    "SGP": "Singaporean",
    "ARE": "Emirati",
    "SAU": "Saudi Arabian",
    "ZAF": "South African",
    "BRA": "Brazilian",
    "MEX": "Mexican",
    "RUS": "Russian",
}


# ============================================================
# DOCUMENT STORE
# ============================================================

def load_document_store() -> dict[str, Any]:

    if not DOCUMENT_STORE.exists():
        return {
            "documents": []
        }

    try:

        with open(
            DOCUMENT_STORE,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

    except (
        json.JSONDecodeError,
        OSError
    ):

        return {
            "documents": []
        }

    if isinstance(data, dict):

        documents = data.get(
            "documents",
            []
        )

        if isinstance(
            documents,
            list
        ):

            return {
                "documents": documents
            }

    if isinstance(data, list):

        return {
            "documents": data
        }

    return {
        "documents": []
    }


def save_document_store(
    store: dict[str, Any]
) -> None:

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        DOCUMENT_STORE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            store,
            file,
            indent=4,
            ensure_ascii=False
        )

def get_document_fingerprint(document: dict[str, Any]) -> str:
    """Identify duplicate processed documents independently of filename."""
    evidence_list = document.get("evidence", [])

    if not isinstance(evidence_list, list):
        evidence_list = []

    normalized_evidence = []

    for item in evidence_list:
        if not isinstance(item, dict):
            continue

        # Ignore filename and storage path: they can differ
        # even when the underlying document is identical.
        normalized_evidence.append({
            "page": item.get("page"),
            "content_type": item.get("content_type"),
            "field": str(item.get("field", "")).strip().lower(),
            "value": item.get("value"),
            "content": item.get("content", item.get("text", "")),
            "description": item.get("description", ""),
        })

    normalized_evidence.sort(
        key=lambda item: json.dumps(
            item,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
    )

    serialized = json.dumps(
        normalized_evidence,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()

def store_processed_document(
    processed_document: dict[str, Any],
) -> None:
    store = load_document_store()
    documents = store.get("documents", [])

    if not isinstance(documents, list):
        documents = []

    new_fingerprint = get_document_fingerprint(
        processed_document
    )

    updated_documents = []

    for existing in documents:
        if not isinstance(existing, dict):
            continue

        # Replace an older version with the same display name.
        same_name = (
            str(existing.get("document", "")).strip().casefold()
            == str(processed_document.get("document", "")).strip().casefold()
        )

        # Also remove duplicate copies saved under another filename.
        same_content = (
            get_document_fingerprint(existing) == new_fingerprint
        )

        if same_name or same_content:
            continue

        updated_documents.append(existing)

    updated_documents.append(processed_document)
    store["documents"] = updated_documents
    save_document_store(store)

def get_processed_documents() -> list[dict[str, Any]]:

    store = load_document_store()

    documents = store.get(
        "documents",
        []
    )

    if not isinstance(
        documents,
        list
    ):

        return []

    return [
        document
        for document in documents
        if isinstance(
            document,
            dict
        )
    ]


# ============================================================
# OCR PREPROCESSING
# ============================================================

def preprocess_image(
    image: Image.Image
) -> Image.Image:

    """
    Prepare an image for Tesseract OCR.
    """

    image = image.convert(
        "RGB"
    )

    image = ImageOps.grayscale(
        image
    )

    width, height = image.size

    scale = 4

    image = image.resize(
        (
            width * scale,
            height * scale
        ),
        Image.Resampling.LANCZOS
    )

    image = ImageOps.autocontrast(
        image
    )

    image = ImageEnhance.Contrast(
        image
    ).enhance(2.0)

    image = ImageEnhance.Sharpness(
        image
    ).enhance(2.5)

    image = image.filter(
        ImageFilter.SHARPEN
    )

    return image


# ============================================================
# OCR CLEANING
# ============================================================

def clean_ocr_text(
    text: str
) -> str:

    if not text:
        return ""

    text = text.replace(
        "\r",
        "\n"
    )

    lines = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        line = re.sub(
            r"[ \t]+",
            " ",
            line
        )

        lines.append(
            line
        )

    return "\n".join(
        lines
    )


def normalize_ocr_line(
    line: str
) -> str:

    normalized = line.strip()

    replacements = {

        "INOIAN": "INDIAN",
        "INOIA": "INDIA",
        "INDlAN": "INDIAN",

        "lND": "IND",
        "lNDIAN": "INDIAN",

        "«": "<",
        "‹": "<",
        "﹤": "<",
        "＜": "<",
    }

    for wrong, correct in replacements.items():

        normalized = normalized.replace(
            wrong,
            correct
        )

    return normalized


# ============================================================
# OCR QUALITY CHECK
# ============================================================

def assess_ocr_quality(
    text: str,
    passport_mode: bool = False
) -> str:

    """
    Returns:

        good
        poor
        empty

    This does NOT try to determine whether
    the extracted information is true.

    It only determines whether the OCR output
    looks usable enough to continue.
    """

    if not text or not text.strip():

        return "empty"

    cleaned = text.strip()

    if len(cleaned) < 30:

        return "poor"

    letters = len(
        re.findall(
            r"[A-Za-z]",
            cleaned
        )
    )

    words = re.findall(
        r"[A-Za-z]{2,}",
        cleaned
    )

    if passport_mode:

        upper = cleaned.upper()

        has_passport_signal = any(
            signal in upper
            for signal in [
                "PASSPORT",
                "NATIONALITY",
                "SURNAME",
                "GIVEN",
                "IND",
                "P<",
                "<<",
            ]
        )

        if not has_passport_signal:

            return "poor"

        if letters < 20:

            return "poor"

    if letters < 20:

        return "poor"

    if len(words) < 4:

        return "poor"

    return "good"


# ============================================================
# TESSERACT OCR
# ============================================================

def perform_ocr(
    image: Image.Image,
    passport_mode: bool = False
) -> str:

    """
    Run Tesseract OCR with a few configurations.

    Passport documents benefit from OCR configuration
    optimized for sparse text.
    """

    processed = preprocess_image(
        image
    )

    configs = []

    if passport_mode:

        configs = [
            "--oem 3 --psm 6",
            "--oem 3 --psm 11",
            "--oem 3 --psm 12",
        ]

    else:

        configs = [
            "--oem 3 --psm 6",
            "--oem 3 --psm 11",
        ]

    outputs = []

    for config in configs:

        try:

            text = pytesseract.image_to_string(
                processed,
                config=config
            )

            text = clean_ocr_text(
                text
            )

            if text:
                outputs.append(
                    text
                )

        except Exception as exc:

            print(
                f"Tesseract OCR failed: {exc}"
            )

    if not outputs:

        return ""

    # Prefer the longest usable OCR output.
    outputs.sort(
        key=len,
        reverse=True
    )

    return outputs[0]


# ============================================================
# PDF PAGE RENDERING
# ============================================================

def render_pdf_page(
    pdf_path: str | Path,
    page_number: int,
    dpi: int = 200
) -> Image.Image:

    """
    Render a PDF page into a PIL image.

    page_number is 1-based.
    """

    pdf_path = Path(
        pdf_path
    )

    document = fitz.open(
        str(pdf_path)
    )

    try:

        page_index = page_number - 1

        if (
            page_index < 0
            or page_index >= len(document)
        ):

            raise IndexError(
                f"Invalid PDF page number: {page_number}"
            )

        page = document[
            page_index
        ]

        scale = dpi / 72

        matrix = fitz.Matrix(
            scale,
            scale
        )

        pixmap = page.get_pixmap(
            matrix=matrix,
            alpha=False
        )

        image = Image.frombytes(
            "RGB",
            [
                pixmap.width,
                pixmap.height
            ],
            pixmap.samples
        )

        return image

    finally:

        document.close()


def extract_visual_evidence_from_pdf(
    file_path: str | Path,
    existing_evidence: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Inspect PDF pages likely to contain visual information."""

    if not ENABLE_VISION_FALLBACK or vision_client is None:
        return []

    file_path = Path(file_path)
    visual_evidence: list[dict[str, Any]] = []

    # Avoid reprocessing pages already inspected by vision.
    existing_vision_pages = {
        item.get("page")
        for item in existing_evidence
        if isinstance(item, dict)
        and item.get("content_type") == "vision"
    }

    try:
        with fitz.open(str(file_path)) as pdf:
            processed_pages = 0

            for page_number, page in enumerate(pdf, start=1):
                if page_number in existing_vision_pages:
                    continue

                try:
                    has_images = bool(page.get_images(full=True))
                    drawing_count = len(page.get_drawings())
                except Exception as exc:
                    print(
                        f"[VISUAL DETECTION WARNING] "
                        f"{file_path.name}, page {page_number}: {exc}"
                    )
                    continue

                is_visual_candidate = (
                    has_images
                    or drawing_count >= MIN_VECTOR_DRAWINGS_FOR_VISION
                )

                if not is_visual_candidate:
                    continue

                if processed_pages >= MAX_VISUAL_PAGES_PER_PDF:
                    print(
                        f"[VISION LIMIT] {file_path.name}: "
                        f"maximum {MAX_VISUAL_PAGES_PER_PDF} "
                        f"additional pages reached"
                    )
                    break

                processed_pages += 1

                try:
                    image = render_pdf_page(
                        file_path,
                        page_number,
                        dpi=200,
                    )

                    results = vision_extract_document(
                        image=image,
                        document_name=file_path.name,
                        page=page_number,
                        passport_mode=False,
                    )

                    if not isinstance(results, list):
                        continue

                    for item in results:
                        if not isinstance(item, dict):
                            continue

                        if item.get("content_type") != "vision":
                            continue

                        if not str(item.get("content", "")).strip():
                            continue

                        visual_evidence.append(item)

                    print(
                        f"[VISUAL PAGE COMPLETE] "
                        f"{file_path.name}, page {page_number}"
                    )

                except Exception as exc:
                    print(
                        f"[VISUAL PAGE WARNING] "
                        f"{file_path.name}, page {page_number}: {exc}"
                    )

    except Exception as exc:
        print(
            f"[VISUAL PDF WARNING] {file_path.name}: {exc}"
        )

    return visual_evidence

# ============================================================
# VISION IMAGE PREPARATION
# ============================================================

def prepare_image_for_vision(
    image: Image.Image
) -> Image.Image:

    """
    Prepare an image for the vision model without destroying
    important visual information.
    """

    image = image.convert(
        "RGB"
    )

    max_dimension = 1800

    width, height = image.size

    largest_dimension = max(
        width,
        height
    )

    if largest_dimension > max_dimension:

        scale = (
            max_dimension
            / largest_dimension
        )

        image = image.resize(
            (
                int(width * scale),
                int(height * scale)
            ),
            Image.Resampling.LANCZOS
        )

    return image


# ============================================================
# IMAGE -> BASE64
# ============================================================

def image_to_base64(
    image: Image.Image
) -> str:

    from io import BytesIO

    buffer = BytesIO()

    image.save(
        buffer,
        format="PNG"
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode(
        "utf-8"
    )


# ============================================================
# VISION DOCUMENT EXTRACTION
# ============================================================

def vision_extract_document(
    image: Image.Image,
    document_name: str,
    page: int,
    passport_mode: bool = False
) -> list[dict[str, Any]]:

    """
    Extract structured information and visual information
    from a document image using a vision model.

    The output is converted into the same evidence format
    used by the rest of the Document Intelligence Agent.
    """

    if vision_client is None:

        print(
            "Vision extraction skipped: "
            "GROQ_API_KEY is not configured."
        )

        return []

    image = prepare_image_for_vision(
        image
    )

    image_base64 = image_to_base64(
        image
    )

    # ========================================================
    # VISION PROMPT
    # ========================================================

    if passport_mode:

        document_instruction = """
This image may be a passport or identity document.

Extract only information that is visibly present in the
document.

Pay special attention to:

- full name
- nationality
- nationality code
- date of birth
- passport/document number
- document type
- MRZ information
- other clearly visible identity-document text
"""

    else:

        document_instruction = """
This is a general document page.

Extract clearly visible structured information when present.
"""

    prompt = f"""
You are a document vision extraction system.

{document_instruction}

Also inspect the visible visual elements on the page.

Describe only clearly visible visual elements such as:

- photographs
- signatures
- stamps
- logos
- diagrams
- charts
- handwriting
- document layout
- visible graphical elements

Do NOT identify a person based only on their photograph.

Do NOT infer nationality, gender, identity, profession,
or other unsupported facts from visual appearance.

Do NOT invent information.

If a field is not clearly visible, return null.

Return ONLY valid JSON.

Use exactly this schema:

{{
  "document_type": "passport_or_identity | general_document | other",
  "name": null,
  "nationality": null,
  "nationality_code": null,
  "date_of_birth": null,
  "document_number": null,
  "raw_text": "",
  "visual_description": "",
  "confidence": "high | medium | low"
}}

Document name:
{document_name}

Page:
{page}
"""

    # ========================================================
    # API REQUEST
    # ========================================================

    try:

        response = vision_client.chat.completions.create(
            model=GROQ_VISION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt,
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": (
                                    "data:image/png;base64,"
                                    f"{image_base64}"
                                )
                            },
                        },
                    ],
                }
            ],
            temperature=0,
        )

    except Exception as exc:

        print(
            f"Vision model request failed: {exc}"
        )

        return []

    # ========================================================
    # RESPONSE EXTRACTION
    # ========================================================

    try:

        content = (
            response.choices[0]
            .message
            .content
        )

    except Exception as exc:

        print(
            f"Could not read vision response: {exc}"
        )

        return []

    if not content:

        return []

    content = content.strip()

    # --------------------------------------------------------
    # Remove markdown JSON fences if model returns them.
    # --------------------------------------------------------

    if content.startswith(
        "```"
    ):

        content = re.sub(
            r"^```(?:json)?",
            "",
            content,
            flags=re.IGNORECASE
        )

        content = re.sub(
            r"```$",
            "",
            content
        )

        content = content.strip()

    # ========================================================
    # JSON PARSING
    # ========================================================

    try:

        data = json.loads(
            content
        )

    except json.JSONDecodeError:

        # ----------------------------------------------------
        # Try to recover the JSON object from the response.
        # ----------------------------------------------------

        match = re.search(
            r"\{.*\}",
            content,
            flags=re.DOTALL
        )

        if not match:

            print(
                "Vision model did not return valid JSON."
            )

            return []

        try:

            data = json.loads(
                match.group(0)
            )

        except Exception as exc:

            print(
                f"Vision JSON recovery failed: {exc}"
            )

            return []

    if not isinstance(
        data,
        dict
    ):

        return []

    # ========================================================
    # NORMALIZE FIELDS
    # ========================================================

    document_type = data.get(
        "document_type"
    )

    name = data.get(
        "name"
    )

    nationality = data.get(
        "nationality"
    )

    nationality_code = data.get(
        "nationality_code"
    )

    date_of_birth = data.get(
        "date_of_birth"
    )

    document_number = data.get(
        "document_number"
    )

    raw_text = data.get(
        "raw_text",
        ""
    )

    visual_description = data.get(
        "visual_description",
        ""
    )

    confidence = data.get(
        "confidence",
        "medium"
    )

    if document_type is None:
        document_type = "other"

    if raw_text is None:
        raw_text = ""

    if visual_description is None:
        visual_description = ""

    if confidence not in {
        "high",
        "medium",
        "low",
    }:

        confidence = "medium"

    evidence: list[dict[str, Any]] = []

    # ========================================================
    # RAW VISION TEXT EVIDENCE
    # ========================================================

    if str(raw_text).strip():

        evidence.append(
            {
                "document": document_name,
                "page": page,
                "content_type": "vision",
                "content": str(
                    raw_text
                ).strip(),
                "source": "vision",
                "confidence": confidence,
            }
        )

    # ========================================================
    # VISUAL DESCRIPTION EVIDENCE
    # ========================================================

    if str(
        visual_description
    ).strip():

        evidence.append(
            {
                "document": document_name,
                "page": page,
                "content_type": "vision",
                "content": str(
                    visual_description
                ).strip(),
                "source": "vision",
                "confidence": confidence,
            }
        )

    # ========================================================
    # STRUCTURED FIELD HELPER
    # ========================================================

    def add_structured_field(
        field: str,
        value: Any
    ) -> None:

        if value is None:
            return

        value_text = str(
            value
        ).strip()

        if not value_text:
            return

        evidence.append(
            {
                "document": document_name,
                "page": page,
                "content_type": "structured_field",
                "field": field,
                "value": value_text,
                "source": "vision",
                "confidence": confidence,
            }
        )

    # ========================================================
    # STRUCTURED FIELDS
    # ========================================================

    add_structured_field(
        "document_type",
        document_type
    )

    add_structured_field(
        "name",
        name
    )

    add_structured_field(
        "nationality",
        nationality
    )

    add_structured_field(
        "nationality_code",
        nationality_code
    )

    add_structured_field(
        "date_of_birth",
        date_of_birth
    )

    add_structured_field(
        "document_number",
        document_number
    )

    return evidence

# ============================================================
# PASSPORT / IDENTITY HELPERS
# ============================================================

def detect_passport_document(
    filename: str,
    text: str = ""
) -> bool:

    """
    Detect whether a document is likely a passport/identity
    document.

    This is only used to choose better OCR/vision processing.
    It is NOT used as the final answer to a user question.
    """

    filename_lower = str(
        filename or ""
    ).lower()

    filename_signals = [
        "passport",
        "pass",
        "identity",
        "id_card",
        "id-card",
        "aadhaar",
        "aadhar",
        "national_id",
        "national-id",
    ]

    if any(
        signal in filename_lower
        for signal in filename_signals
    ):

        return True

    text_upper = str(
        text or ""
    ).upper()

    document_signals = [
        "PASSPORT",
        "NATIONALITY",
        "DATE OF BIRTH",
        "DATE OF BIRTH",
        "SURNAME",
        "GIVEN NAMES",
        "PASSPORT NO",
        "DOCUMENT NO",
        "P<",
    ]

    signal_count = sum(
        1
        for signal in document_signals
        if signal in text_upper
    )

    return signal_count >= 2


# ============================================================
# STRUCTURED FIELD EXTRACTION FROM TEXT
# ============================================================

def extract_structured_fields_from_text(
    text: str,
    document_name: str,
    page: int,
    source: str = "text"
) -> list[dict[str, Any]]:

    """
    Extract obvious structured fields from OCR/text.

    This is deliberately conservative.

    It should create evidence only when the field/value
    relationship is reasonably clear.
    """

    if not text:
        return []

    evidence = []

    lines = [
        normalize_ocr_line(
            line
        )
        for line in str(text).splitlines()
        if line.strip()
    ]

    # ========================================================
    # Helper
    # ========================================================

    def add_field(
        field: str,
        value: str
    ):

        value = str(
            value or ""
        ).strip()

        if not value:
            return

        evidence.append(
            {
                "document": document_name,
                "page": page,
                "content_type": "structured_field",
                "field": field,
                "value": value,
                "source": source,
                "confidence": "medium",
            }
        )

    # ========================================================
    # FIELD LABEL PATTERNS
    # ========================================================

    patterns = {
        "name": [
            r"^\s*(?:full\s+name|name)\s*[:\-]\s*(.+)$",
            r"^\s*given\s+names?\s*[:\-]\s*(.+)$",
        ],

        "nationality": [
            r"^\s*nationality\s*[:\-]\s*(.+)$",
            r"^\s*citizenship\s*[:\-]\s*(.+)$",
        ],

        "date_of_birth": [
            r"^\s*date\s+of\s+birth\s*[:\-]\s*(.+)$",
            r"^\s*dob\s*[:\-]\s*(.+)$",
            r"^\s*birth\s+date\s*[:\-]\s*(.+)$",
        ],

        "document_number": [
            r"^\s*passport\s+(?:no|number)\s*[:\-]\s*(.+)$",
            r"^\s*document\s+(?:no|number)\s*[:\-]\s*(.+)$",
            r"^\s*document\s+id\s*[:\-]\s*(.+)$",
        ],

        "gender": [
            r"^\s*gender\s*[:\-]\s*(.+)$",
            r"^\s*sex\s*[:\-]\s*(.+)$",
        ],

        "nationality_code": [
            r"^\s*nationality\s+code\s*[:\-]\s*(.+)$",
        ],
    }

    # ========================================================
    # Process lines
    # ========================================================

    for line in lines:

        for field, field_patterns in patterns.items():

            for pattern in field_patterns:

                match = re.search(
                    pattern,
                    line,
                    flags=re.IGNORECASE
                )

                if match:

                    value = match.group(
                        1
                    ).strip()

                    # Remove obvious trailing punctuation.
                    value = value.rstrip(
                        ".,;"
                    )

                    if value:

                        add_field(
                            field,
                            value
                        )

                    break

    # ========================================================
    # COUNTRY CODE / NATIONALITY DETECTION
    # ========================================================

    upper_text = text.upper()

    for code, nationality in COUNTRY_CODES.items():

        pattern = (
            rf"\b{re.escape(code)}\b"
        )

        if re.search(
            pattern,
            upper_text
        ):

            add_field(
                "nationality_code",
                code
            )

            # Only add nationality if the text contains
            # a strong nationality-related signal.
            if any(
                signal in upper_text
                for signal in [
                    "NATIONALITY",
                    "CITIZENSHIP",
                ]
            ):

                add_field(
                    "nationality",
                    nationality
                )

            break

    return evidence


# ============================================================
# TABLE EXTRACTION
# ============================================================

def normalize_table_cell(
    value: Any
) -> str:

    if value is None:
        return ""

    text = str(
        value
    )

    text = text.replace(
        "\n",
        " "
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def normalize_table(
    table: list[list[Any]]
) -> list[list[str]]:

    normalized = []

    for row in table:

        if not isinstance(
            row,
            list
        ):

            continue

        normalized_row = [
            normalize_table_cell(
                cell
            )
            for cell in row
        ]

        # Remove completely empty rows.
        if any(
            cell.strip()
            for cell in normalized_row
        ):

            normalized.append(
                normalized_row
            )

    return normalized


def table_to_text(
    table: list[list[str]]
) -> str:

    if not table:
        return ""

    lines = []

    for row in table:

        line = " | ".join(
            cell
            for cell in row
        )

        if line.strip():

            lines.append(
                line
            )

    return "\n".join(
        lines
    )

def extract_tables_from_pdf(
    pdf_path: str | Path
) -> list[dict[str, Any]]:
    """
    Extract tables from every PDF page.

    Strategy:
    1. Try normal pdfplumber table extraction.
    2. If no table is detected, use a fallback based on
       the X/Y positions of PDF text.

    The fallback is useful for borderless tables where
    the PDF visually looks like a table but has no borders.
    """

    pdf_path = Path(pdf_path)

    tables = []

    def extract_borderless_table(page):
        """
        Extract a table from positioned PDF text when
        pdfplumber.extract_tables() cannot detect it.

        This works by:
        - detecting the header row
        - finding the X-position of each column
        - creating column boundaries between headers
        - assigning each word to the correct column
        """

        try:
            words = page.extract_words(
                x_tolerance=2,
                y_tolerance=3,
                keep_blank_chars=False,
            )
        except Exception as exc:
            print(
                f"Borderless table word extraction failed: {exc}"
            )
            return None

        if not words:
            return None

        # ---------------------------------------------------------
        # 1. Group words into visual rows using their Y position
        # ---------------------------------------------------------
        rows = {}

        for word in words:
            try:
                top = float(word.get("top", 0))
            except Exception:
                continue

            # Small rounding groups words that belong to
            # the same visual line.
            row_key = round(top, 1)

            rows.setdefault(
                row_key,
                []
            ).append(word)

        # ---------------------------------------------------------
        # 2. Find a likely table header
        # ---------------------------------------------------------
        required_headers = {
            "restaurant",
            "item",
        }

        known_headers = {
            "calories",
            "cal_fat",
            "total_fat",
            "sat_fat",
            "trans_fat",
            "cholesterol",
            "sodium",
            "total_carb",
            "fiber",
            "sugar",
            "protein",
            "vit_a",
            "vit_c",
            "calcium",
            "salad",
        }

        header_key = None
        header_words = None

        for row_key, row_words in sorted(
            rows.items()
        ):
            row_words = sorted(
                row_words,
                key=lambda word: float(
                    word.get("x0", 0)
                ),
            )

            row_texts = {
                str(word.get("text", ""))
                .strip()
                .lower()
                for word in row_words
            }

            known_match_count = len(
                row_texts & known_headers
            )

            if (
                required_headers.issubset(row_texts)
                and known_match_count >= 4
            ):
                header_key = row_key
                header_words = row_words
                break

        # No suitable header = not a detectable borderless table
        if not header_words:
            return None

        # ---------------------------------------------------------
        # 3. Build column names and X positions
        # ---------------------------------------------------------
        headers = [
            str(word.get("text", "")).strip()
            for word in header_words
        ]

        centers = []

        for word in header_words:
            x0 = float(word.get("x0", 0))
            x1 = float(word.get("x1", x0))

            centers.append(
                (x0 + x1) / 2
            )

        if len(headers) < 4:
            return None

        # ---------------------------------------------------------
        # 4. Create boundaries between columns
        #
        # Example:
        #
        # restaurant | item | calories | total_fat | ...
        #       ↑        ↑        ↑
        #       |        |        |
        #      column boundaries
        # ---------------------------------------------------------
        boundaries = [
            float("-inf")
        ]

        for index in range(
            len(centers) - 1
        ):
            boundary = (
                centers[index]
                + centers[index + 1]
            ) / 2

            boundaries.append(
                boundary
            )

        boundaries.append(
            float("inf")
        )

        # ---------------------------------------------------------
        # 5. Start table with header row
        # ---------------------------------------------------------
        table = [
            headers
        ]

        # ---------------------------------------------------------
        # 6. Convert every following PDF text row
        #    into a structured table row
        # ---------------------------------------------------------
        for row_key, row_words in sorted(
            rows.items()
        ):
            # Ignore header and anything above it
            if row_key <= header_key:
                continue

            cells = [
                ""
                for _ in headers
            ]

            for word in sorted(
                row_words,
                key=lambda item: float(
                    item.get("x0", 0)
                ),
            ):
                try:
                    x0 = float(
                        word.get("x0", 0)
                    )
                    x1 = float(
                        word.get("x1", x0)
                    )
                except Exception:
                    continue

                word_center = (
                    x0 + x1
                ) / 2

                column_index = None

                for index in range(
                    len(headers)
                ):
                    if (
                        boundaries[index]
                        <= word_center
                        < boundaries[index + 1]
                    ):
                        column_index = index
                        break

                if column_index is None:
                    continue

                value = str(
                    word.get("text", "")
                ).strip()

                if not value:
                    continue

                if cells[column_index]:
                    cells[column_index] += (
                        " " + value
                    )
                else:
                    cells[column_index] = value

            # -----------------------------------------------------
            # 7. Basic validation
            #
            # Avoid treating random PDF text such as paragraphs
            # or page numbers as table rows.
            # -----------------------------------------------------
            non_empty_cells = sum(
                bool(cell.strip())
                for cell in cells
            )

            has_numeric_data = any(
                re.search(
                    r"\d",
                    cell
                )
                for cell in cells[2:]
                if cell
            )

            if (
                non_empty_cells >= 4
                and has_numeric_data
            ):
                table.append(cells)

        # Need header + at least one data row
        if len(table) < 2:
            return None

        return table

    # =============================================================
    # MAIN PDF PROCESSING
    # =============================================================

    try:
        with pdfplumber.open(
            pdf_path
        ) as pdf:

            for page_number, page in enumerate(
                pdf.pages,
                start=1
            ):

                extracted_tables = []

                # -------------------------------------------------
                # STEP 1
                # Normal pdfplumber table extraction
                # -------------------------------------------------
                try:
                    extracted_tables = (
                        page.extract_tables()
                    )

                except Exception as exc:
                    print(
                        f"Table extraction failed "
                        f"on page {page_number}: {exc}"
                    )

                # -------------------------------------------------
                # STEP 2
                # If normal extraction failed,
                # try borderless-table fallback
                # -------------------------------------------------
                if not extracted_tables:

                    print(
                        f"No conventional table found "
                        f"on page {page_number}. "
                        f"Trying borderless-table fallback..."
                    )

                    fallback_table = (
                        extract_borderless_table(
                            page
                        )
                    )

                    if fallback_table:

                        extracted_tables = [
                            fallback_table
                        ]

                        print(
                            f"Borderless table detected "
                            f"on page {page_number}: "
                            f"{len(fallback_table) - 1} "
                            f"data rows"
                        )

                # -------------------------------------------------
                # STEP 3
                # Nothing found on this page
                # -------------------------------------------------
                if not extracted_tables:
                    continue

                # -------------------------------------------------
                # STEP 4
                # Normalize and store tables
                # -------------------------------------------------
                for table_index, table in enumerate(
                    extracted_tables
                ):

                    if not table:
                        continue

                    normalized = normalize_table(
                        table
                    )

                    if not normalized:
                        continue

                    tables.append(
                        {
                            "page": page_number,
                            "table_index": table_index,
                            "table": normalized,
                            "text": table_to_text(
                                normalized
                            ),
                        }
                    )

    except Exception as exc:

        print(
            f"PDF table extraction failed: {exc}"
        )

    print(
        f"Total tables extracted from PDF: "
        f"{len(tables)}"
    )

    return tables

# ============================================================
# TABLE EVIDENCE CONVERSION
# ============================================================

def table_results_to_evidence(
    table_results: list[dict[str, Any]],
    document_name: str
) -> list[dict[str, Any]]:

    evidence = []

    for table_result in table_results:

        if not isinstance(
            table_result,
            dict
        ):

            continue

        table = table_result.get(
            "table"
        )

        if not isinstance(
            table,
            list
        ):

            continue

        if not table:
            continue

        evidence.append(
            {
                "document": document_name,
                "page": table_result.get(
                    "page"
                ),
                "content_type": "table",
                "content": table,
                "source": "pdfplumber",
                "table_index": table_result.get(
                    "table_index"
                ),
            }
        )

    return evidence


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_text(
    pdf_path: str | Path
) -> list[dict[str, Any]]:

    """
    Extract selectable text page-by-page.

    Page numbers are 1-based.
    """

    pdf_path = Path(
        pdf_path
    )

    results = []

    try:

        document = fitz.open(
            str(pdf_path)
        )

    except Exception as exc:

        print(
            f"Could not open PDF: {exc}"
        )

        return results

    try:

        for page_number, page in enumerate(
            document,
            start=1
        ):

            try:

                text = page.get_text(
                    "text"
                )

            except Exception as exc:

                print(
                    f"PDF text extraction failed "
                    f"on page {page_number}: {exc}"
                )

                text = ""

            text = clean_ocr_text(
                text
            )

            if text:

                results.append(
                    {
                        "page": page_number,
                        "text": text,
                    }
                )

    finally:

        document.close()

    return results


# ============================================================
# PDF OCR EXTRACTION
# ============================================================

def extract_pdf_ocr(
    pdf_path: str | Path,
    pages: list[int] | None = None,
    passport_mode: bool = False
) -> list[dict[str, Any]]:

    """
    OCR selected PDF pages.

    If pages is None, process every page.
    """

    pdf_path = Path(
        pdf_path
    )

    results = []

    try:

        document = fitz.open(
            str(pdf_path)
        )

    except Exception as exc:

        print(
            f"Could not open PDF for OCR: {exc}"
        )

        return results

    try:

        if pages is None:

            page_numbers = list(
                range(
                    1,
                    len(document) + 1
                )
            )

        else:

            page_numbers = pages

        for page_number in page_numbers:

            page_index = (
                page_number - 1
            )

            if (
                page_index < 0
                or page_index >= len(document)
            ):

                continue

            try:

                page = document[
                    page_index
                ]

                pixmap = page.get_pixmap(
                    matrix=fitz.Matrix(
                        2,
                        2
                    ),
                    alpha=False
                )

                image = Image.frombytes(
                    "RGB",
                    [
                        pixmap.width,
                        pixmap.height
                    ],
                    pixmap.samples
                )

                text = perform_ocr(
                    image,
                    passport_mode=passport_mode
                )

                text = clean_ocr_text(
                    text
                )

                if text:

                    results.append(
                        {
                            "page": page_number,
                            "text": text,
                        }
                    )

            except Exception as exc:

                print(
                    f"OCR failed on page "
                    f"{page_number}: {exc}"
                )

    finally:

        document.close()

    return results


# ============================================================
# IMAGE DOCUMENT PROCESSING
# ============================================================

def process_image(
    path: str | Path
) -> dict[str, Any]:

    """
    Process JPG/JPEG/PNG documents.

    Pipeline:

        image
          ↓
        OCR
          ↓
        structured fields
          ↓
        optional vision fallback
          ↓
        evidence
    """

    path = Path(
        path
    )

    evidence = []

    try:

        image = Image.open(
            path
        )

        image.load()

    except Exception as exc:

        raise RuntimeError(
            f"Could not open image: {exc}"
        )

    # ========================================================
    # OCR
    # ========================================================

    ocr_text = perform_ocr(
        image
    )

    ocr_text = clean_ocr_text(
        ocr_text
    )

    document_name = path.name

    is_passport = detect_passport_document(
        document_name,
        ocr_text
    )

    # ========================================================
    # If likely passport, rerun with passport mode
    # ========================================================

    if is_passport:

        passport_ocr = perform_ocr(
            image,
            passport_mode=True
        )

        passport_ocr = clean_ocr_text(
            passport_ocr
        )

        if len(passport_ocr) > len(
            ocr_text
        ):

            ocr_text = passport_ocr

    # ========================================================
    # OCR EVIDENCE
    # ========================================================

    if ocr_text:

        evidence.append(
            {
                "document": document_name,
                "page": 1,
                "content_type": "ocr",
                "content": ocr_text,
                "source": "tesseract",
            }
        )

        evidence.extend(
            extract_structured_fields_from_text(
                ocr_text,
                document_name,
                1,
                source="ocr"
            )
        )

    # ========================================================
    # VISION
    # ========================================================

    ocr_quality = assess_ocr_quality(
        ocr_text,
        passport_mode=is_passport
    )

    if (
        ENABLE_VISION_FALLBACK
        and vision_client is not None
    ):

        # For image documents, vision is useful even when OCR
        # is technically readable because the image may contain
        # visual information not represented by OCR.
        vision_evidence = (
            vision_extract_document(
                image=image,
                document_name=document_name,
                page=1,
                passport_mode=is_passport,
            )
        )

        if vision_evidence:

            evidence.extend(
                vision_evidence
            )

    # ========================================================
    # RESULT
    # ========================================================

    structured_fields = [
        item
        for item in evidence
        if isinstance(
            item,
            dict
        )
        and item.get(
            "content_type"
        ) == "structured_field"
    ]

    return {
        "document": document_name,
        "file_type": path.suffix.lower(),
        "document_type": (
            "passport_or_identity"
            if is_passport
            else "image_document"
        ),
        "path": str(
            path
        ),
        "evidence_count": len(
            evidence
        ),
        "structured_field_count": len(
            structured_fields
        ),
        "ocr_quality": ocr_quality,
        "evidence": evidence,
    }

# ============================================================
# PDF DOCUMENT PROCESSING
# ============================================================

def process_pdf(
    path: str | Path,
    original_filename: str | None = None,
) -> dict[str, Any]:

    """
    Complete PDF processing pipeline.

    Handles selectable text, OCR, tables, passports,
    identity documents, vision fallback, and structured fields.
    """

    path = Path(path)

    # Preserve the user-visible filename instead of the UUID.
    document_name = original_filename or path.name

    evidence: list[dict[str, Any]] = []

    # ========================================================
    # STEP 1 — EXTRACT SELECTABLE TEXT
    # ========================================================

    text_pages = extract_pdf_text(
        path
    )

    combined_text = "\n".join(
        page.get(
            "text",
            ""
        )
        for page in text_pages
        if isinstance(
            page,
            dict
        )
    )

    combined_text = clean_ocr_text(
        combined_text
    )

    # ========================================================
    # STEP 2 — DETECT PASSPORT / IDENTITY DOCUMENT
    # ========================================================

    passport_mode = detect_passport_document(
        document_name,
        combined_text
    )

    # ========================================================
    # STEP 3 — ADD SELECTABLE TEXT EVIDENCE
    # ========================================================

    for page_data in text_pages:

        if not isinstance(
            page_data,
            dict
        ):

            continue

        page_number = page_data.get(
            "page"
        )

        text = page_data.get(
            "text",
            ""
        )

        text = clean_ocr_text(
            text
        )

        if not text:
            continue

        evidence.append(
            {
                "document": document_name,
                "page": page_number,
                "content_type": "text",
                "content": text,
                "source": "pymupdf",
            }
        )

        # ----------------------------------------------------
        # Extract structured fields from selectable text.
        # ----------------------------------------------------

        evidence.extend(
            extract_structured_fields_from_text(
                text=text,
                document_name=document_name,
                page=page_number,
                source="text",
            )
        )

    # ========================================================
    # STEP 4 — DETERMINE WHETHER OCR IS REQUIRED
    # ========================================================

    page_quality = []

    for page_data in text_pages:

        if not isinstance(
            page_data,
            dict
        ):
            continue

        page_number = page_data.get(
            "page"
        )

        text = page_data.get(
            "text",
            ""
        )

        quality = assess_ocr_quality(
            text,
            passport_mode=passport_mode
        )

        page_quality.append(
            (
                page_number,
                quality
            )
        )

    # --------------------------------------------------------
    # A PDF with no selectable text needs OCR.
    # A passport/identity document also gets OCR because
    # important fields may be present as scanned content.
    # --------------------------------------------------------

    requires_ocr = (
        not text_pages
        or not combined_text.strip()
        or passport_mode
    )

    # --------------------------------------------------------
    # For mixed PDFs, OCR pages whose selectable text is poor.
    # --------------------------------------------------------

    poor_pages = [
        page_number
        for page_number, quality
        in page_quality
        if quality in {
            "poor",
            "empty",
        }
    ]

    if poor_pages:
        requires_ocr = True

    # ========================================================
    # STEP 5 — OCR
    # ========================================================

    ocr_pages = None

    if requires_ocr:

        if passport_mode:

            # Passport documents are normally short.
            # Process all pages so that the MRZ / identity
            # page is not accidentally skipped.
            ocr_pages = None

        elif poor_pages:

            ocr_pages = poor_pages

    if requires_ocr:

        ocr_results = extract_pdf_ocr(
            path,
            pages=ocr_pages,
            passport_mode=passport_mode,
        )

        for ocr_result in ocr_results:

            if not isinstance(
                ocr_result,
                dict
            ):

                continue

            page_number = ocr_result.get(
                "page"
            )

            ocr_text = ocr_result.get(
                "text",
                ""
            )

            ocr_text = clean_ocr_text(
                ocr_text
            )

            if not ocr_text:
                continue

            # ------------------------------------------------
            # Avoid duplicating OCR if the same exact text
            # already exists as selectable text.
            # ------------------------------------------------

            duplicate = False

            for existing in evidence:

                if not isinstance(
                    existing,
                    dict
                ):
                    continue

                if existing.get(
                    "content_type"
                ) != "text":
                    continue

                if existing.get(
                    "page"
                ) != page_number:
                    continue

                existing_text = str(
                    existing.get(
                        "content",
                        ""
                    )
                ).strip()

                if (
                    existing_text
                    and existing_text
                    == ocr_text
                ):

                    duplicate = True
                    break

            if not duplicate:

                evidence.append(
                    {
                        "document": document_name,
                        "page": page_number,
                        "content_type": "ocr",
                        "content": ocr_text,
                        "source": "tesseract",
                    }
                )

            # ------------------------------------------------
            # Structured fields from OCR
            # ------------------------------------------------

            evidence.extend(
                extract_structured_fields_from_text(
                    text=ocr_text,
                    document_name=document_name,
                    page=page_number,
                    source="ocr",
                )
            )

    # ========================================================
    # STEP 6 — TABLE EXTRACTION
    # ========================================================

    table_results = extract_tables_from_pdf(
        path
    )

    evidence.extend(
        table_results_to_evidence(
            table_results,
            document_name
        )
    )

    # ========================================================
    # STEP 7 — VISION
    # ========================================================

    # Vision is particularly useful for:
    #
    # - passports
    # - scanned IDs
    # - pages where OCR is poor
    # - photographs
    # - signatures
    # - stamps
    # - diagrams
    # - charts
    # - other visual information
    #
    # We keep the existing fallback behavior rather than
    # sending every normal text page unnecessarily.

    if (
        ENABLE_VISION_FALLBACK
        and vision_client is not None
    ):

        vision_pages = []

        # ----------------------------------------------------
        # Passport / identity documents
        # ----------------------------------------------------

        if passport_mode:

            try:

                pdf_document = fitz.open(
                    str(path)
                )

                vision_pages = list(
                    range(
                        1,
                        len(pdf_document) + 1
                    )
                )

                pdf_document.close()

            except Exception as exc:

                print(
                    f"Could not determine vision pages: {exc}"
                )

        # ----------------------------------------------------
        # Poor OCR pages
        # ----------------------------------------------------

        elif poor_pages:

            vision_pages = poor_pages

        # ----------------------------------------------------
        # Completely image-based PDF
        # ----------------------------------------------------

        elif not text_pages:

            try:

                pdf_document = fitz.open(
                    str(path)
                )

                vision_pages = list(
                    range(
                        1,
                        len(pdf_document) + 1
                    )
                )

                pdf_document.close()

            except Exception as exc:

                print(
                    f"Could not determine image PDF pages: {exc}"
                )

        # ----------------------------------------------------
        # Limit automatic vision processing.
        #
        # The agent's search_vision() function can perform
        # bounded on-demand processing later if necessary.
        # ----------------------------------------------------

        vision_pages = vision_pages[:10]

        for page_number in vision_pages:

            try:

                image = render_pdf_page(
                    path,
                    page_number,
                    dpi=200
                )

                vision_evidence = (
                    vision_extract_document(
                        image=image,
                        document_name=document_name,
                        page=page_number,
                        passport_mode=passport_mode,
                    )
                )

                if vision_evidence:

                    evidence.extend(
                        vision_evidence
                    )

            except Exception as exc:

                print(
                    f"Vision processing failed "
                    f"for {document_name} "
                    f"page {page_number}: {exc}"
                )
    
    # ========================================================
    # STEP 7B — ADDITIONAL VISUAL-PAGE INSPECTION
    # ========================================================

    additional_visual_evidence = extract_visual_evidence_from_pdf(
        path,
        evidence,
    )

    evidence.extend(additional_visual_evidence)

    # ========================================================
    # STEP 8 — DOCUMENT TYPE
    # ========================================================

    if passport_mode:

        document_type = (
            "passport_or_identity"
        )

    elif table_results:

        document_type = (
            "document_with_tables"
        )

    elif text_pages:

        document_type = (
            "text_document"
        )

    else:

        document_type = (
            "scanned_or_image_document"
        )

    # ========================================================
    # STEP 9 — REMOVE INVALID EVIDENCE
    # ========================================================

    cleaned_evidence = []

    for item in evidence:

        if not isinstance(
            item,
            dict
        ):

            continue

        content_type = item.get(
            "content_type"
        )

        # ----------------------------------------------------
        # Text / OCR / vision
        # ----------------------------------------------------

        if content_type in {
            "text",
            "ocr",
            "vision",
        }:

            content = item.get(
                "content",
                ""
            )

            if not str(
                content
            ).strip():

                continue

        # ----------------------------------------------------
        # Structured fields
        # ----------------------------------------------------

        elif content_type == "structured_field":

            value = item.get(
                "value"
            )

            if value is None:
                continue

            if not str(
                value
            ).strip():

                continue

        # ----------------------------------------------------
        # Tables
        # ----------------------------------------------------

        elif content_type == "table":

            table = item.get(
                "content"
            )

            if not isinstance(
                table,
                list
            ):

                continue

            if not table:
                continue

        cleaned_evidence.append(
            item
        )

    # ========================================================
    # STEP 10 — STRUCTURED FIELD COUNT
    # ========================================================

    structured_fields = [
        item
        for item in cleaned_evidence
        if (
            isinstance(
                item,
                dict
            )
            and item.get(
                "content_type"
            )
            == "structured_field"
        )
    ]

    # ========================================================
    # RESULT
    # ========================================================

    return {
        "document": document_name,
        "file_type": path.suffix.lower(),
        "document_type": document_type,
        "path": str(
            path
        ),
        "evidence_count": len(
            cleaned_evidence
        ),
        "structured_field_count": len(
            structured_fields
        ),
        "evidence": cleaned_evidence,
    }


# ============================================================
# DOCX PROCESSING
# ============================================================

def process_docx(
    path: str | Path
) -> dict[str, Any]:

    """
    Extract paragraphs and tables from DOCX.
    """

    path = Path(
        path
    )

    document_name = path.name

    evidence = []

    try:

        document = Document(
            str(path)
        )

    except Exception as exc:

        raise RuntimeError(
            f"Could not open DOCX: {exc}"
        )

    # ========================================================
    # PARAGRAPHS
    # ========================================================

    paragraph_text = []

    for paragraph in document.paragraphs:

        text = paragraph.text.strip()

        if not text:
            continue

        paragraph_text.append(
            text
        )

    if paragraph_text:

        combined_text = "\n".join(
            paragraph_text
        )

        evidence.append(
            {
                "document": document_name,
                "page": 1,
                "content_type": "text",
                "content": combined_text,
                "source": "python-docx",
            }
        )

        evidence.extend(
            extract_structured_fields_from_text(
                text=combined_text,
                document_name=document_name,
                page=1,
                source="text",
            )
        )

    # ========================================================
    # TABLES
    # ========================================================

    for table_index, table in enumerate(
        document.tables
    ):

        rows = []

        for row in table.rows:

            values = []

            for cell in row.cells:

                values.append(
                    normalize_table_cell(
                        cell.text
                    )
                )

            rows.append(
                values
            )

        rows = normalize_table(
            rows
        )

        if not rows:
            continue

        evidence.append(
            {
                "document": document_name,
                "page": 1,
                "content_type": "table",
                "content": rows,
                "source": "python-docx",
                "table_index": table_index,
            }
        )

    structured_fields = [
        item
        for item in evidence
        if (
            isinstance(
                item,
                dict
            )
            and item.get(
                "content_type"
            )
            == "structured_field"
        )
    ]

    return {
        "document": document_name,
        "file_type": path.suffix.lower(),
        "document_type": (
            "docx_document"
        ),
        "path": str(
            path
        ),
        "evidence_count": len(
            evidence
        ),
        "structured_field_count": len(
            structured_fields
        ),
        "evidence": evidence,
    }

# ============================================================
# GENERIC DOCUMENT PROCESSOR
# ============================================================

def process_document(
    path: str | Path,
    original_filename: str | None = None,
) -> dict[str, Any]:
    """
    Main document processing entry point.

    Supported:
    - PDF
    - DOCX
    - JPG
    - JPEG
    - PNG
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Document not found: {path}"
        )

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported document type: {extension}"
        )

    # PDF
    if extension == ".pdf":
        return process_pdf(
            path,
            original_filename=original_filename,
        )

    # DOCX
    if extension == ".docx":
        return process_docx(path)

    # IMAGE
    if extension in {".jpg", ".jpeg", ".png"}:
        return process_image(path)

    raise ValueError(
        f"Unsupported document extension: {extension}"
    )

    # ========================================================
    # PDF
    # ========================================================

    if extension == ".pdf":
        return process_pdf(
            path,
            original_filename=original_filename,
        )

    # ========================================================
    # DOCX
    # ========================================================

    if extension == ".docx":

        return process_docx(
            path
        )

    # ========================================================
    # IMAGE
    # ========================================================

    if extension in {
        ".jpg",
        ".jpeg",
        ".png",
    }:

        return process_image(
            path
        )

    raise ValueError(
        f"Unsupported document extension: {extension}"
    )


# ============================================================
# SIMPLE LOCAL TEST
# ============================================================

if __name__ == "__main__":

    print(
        "Document processing module loaded."
    )

    print(
        "Supported extensions:"
    )

    for extension in sorted(
        SUPPORTED_EXTENSIONS
    ):

        print(
            f"  {extension}"
        )