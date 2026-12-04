from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

DOCUMENT_STORE = DATA_DIR / "documents.json"

VECTOR_DB_DIR = DATA_DIR / "vector_db"


# Make sure required directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

COLLECTION_NAME = "document_text_chunks"

TOP_K_VECTOR = 20

TOP_K_BM25 = 20

TOP_K_FINAL = 15

VECTOR_WEIGHT = 0.60

BM25_WEIGHT = 0.40

CHUNK_SIZE = 350

CHUNK_OVERLAP = 50


# ============================================================
# GLOBAL CACHE
# ============================================================

_embedding_model: SentenceTransformer | None = None

_bm25_index: BM25Okapi | None = None

_bm25_documents: list[dict[str, Any]] = []

_bm25_tokenized_documents: list[list[str]] = []

_current_signature: str | None = None


# ============================================================
# DOCUMENT STORE
# ============================================================

def load_documents() -> list[dict[str, Any]]:
    """
    Load processed documents from data/documents.json.

    Expected structure:

    {
        "documents": [
            {
                "document": "...",
                "file_type": "...",
                "evidence": [...]
            }
        ]
    }
    """

    if not DOCUMENT_STORE.exists():
        return []

    try:
        with open(DOCUMENT_STORE, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (json.JSONDecodeError, OSError):
        return []

    if isinstance(data, dict):
        documents = data.get("documents", [])

        if isinstance(documents, list):
            return [
                document
                for document in documents
                if isinstance(document, dict)
            ]

    if isinstance(data, list):
        return [
            document
            for document in data
            if isinstance(document, dict)
        ]

    return []


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text: str) -> str:
    """
    Normalize text for retrieval.
    """

    if not isinstance(text, str):
        return ""

    return " ".join(text.lower().split())


def tokenize(text: str) -> list[str]:
    """
    Simple tokenizer for BM25.
    """

    normalized = normalize_text(text)

    if not normalized:
        return []

    return normalized.split()


# ============================================================
# CHUNKING
# ============================================================

def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """
    Section-aware chunking for resumes and documents.

    Important sections such as EDUCATION, EXPERIENCE,
    SKILLS, PROJECTS, etc. are kept together whenever
    possible.

    If a section is too large, it is further split
    into smaller overlapping chunks.
    """

    if not isinstance(text, str):
        return []

    text = text.strip()

    if not text:
        return []

    # --------------------------------------------------------
    # SECTION HEADERS
    # --------------------------------------------------------

    section_headers = [
        "PROFESSIONAL SUMMARY",
        "SUMMARY",
        "OBJECTIVE",
        "TECHNICAL SKILLS",
        "SKILLS",
        "PROFESSIONAL EXPERIENCE",
        "EXPERIENCE",
        "WORK EXPERIENCE",
        "KEY PROJECTS",
        "PROJECTS",
        "EDUCATION",
        "CERTIFICATIONS",
        "ACHIEVEMENTS",
        "PUBLICATIONS",
        "INTERNSHIPS",
        "PERSONAL DETAILS",
    ]

    # --------------------------------------------------------
    # NORMALIZE LINES
    # --------------------------------------------------------

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if not lines:
        return []

    # --------------------------------------------------------
    # DETECT SECTIONS
    # --------------------------------------------------------

    sections: list[str] = []

    current_section: list[str] = []

    for line in lines:

        normalized_line = line.upper().strip()

        is_header = False

        for header in section_headers:

            if normalized_line == header:
                is_header = True
                break

        if is_header:

            if current_section:
                sections.append(
                    "\n".join(current_section)
                )

            current_section = [
                line
            ]

        else:

            current_section.append(line)

    # Add final section
    if current_section:
        sections.append(
            "\n".join(current_section)
        )

    # --------------------------------------------------------
    # FALLBACK
    # --------------------------------------------------------

    if not sections:
        sections = [text]

    # --------------------------------------------------------
    # SPLIT LARGE SECTIONS
    # --------------------------------------------------------

    final_chunks: list[str] = []

    for section in sections:

        words = section.split()

        if len(words) <= chunk_size:

            final_chunks.append(
                section.strip()
            )

            continue

        # Large section needs further splitting

        start = 0

        while start < len(words):

            end = start + chunk_size

            chunk_words = words[
                start:end
            ]

            if chunk_words:

                final_chunks.append(
                    " ".join(chunk_words)
                )

            if end >= len(words):
                break

            start = end - overlap

    return [
        chunk
        for chunk in final_chunks
        if chunk.strip()
    ]

# ============================================================
# BUILD RETRIEVAL CORPUS
# ============================================================

def build_corpus(
    documents: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Convert processed document evidence into searchable chunks.

    Only normal text evidence is indexed here.

    Structured fields are handled by search_structured_fields()
    in agent.py.

    Tables are handled by search_tables().
    OCR is handled by search_ocr().
    """

    corpus: list[dict[str, Any]] = []

    for document in documents:

        if not isinstance(document, dict):
            continue

        document_name = document.get("document")

        if not document_name:
            continue

        evidence_list = document.get("evidence", [])

        if not isinstance(evidence_list, list):
            continue

        for evidence_index, evidence in enumerate(evidence_list):

            if not isinstance(evidence, dict):
                continue

            content_type = evidence.get("content_type")

            # Hybrid retrieval is intended for normal text.
            if content_type not in ("text", "vision"):
                continue

            content = evidence.get("content", "")

            if not isinstance(content, str):
                continue

            content = content.strip()

            if not content:
                continue

            page = evidence.get("page", 1)

            chunks = chunk_text(content)

            for chunk_index, chunk in enumerate(chunks):

                if not chunk.strip():
                    continue

                chunk_id_source = (
                    f"{document_name}|"
                    f"{page}|"
                    f"{evidence_index}|"
                    f"{chunk_index}|"
                    f"{chunk}"
                )

                chunk_id = hashlib.md5(
                    chunk_id_source.encode("utf-8")
                ).hexdigest()

                corpus.append(
                    {
                        "id": chunk_id,
                        "document": document_name,
                        "page": page,
                        "content_type": content_type,
                        "content": chunk,
                        "chunk_index": chunk_index,
                    }
                )

    return corpus


# ============================================================
# CORPUS SIGNATURE
# ============================================================

def calculate_corpus_signature(
    corpus: list[dict[str, Any]],
) -> str:
    """
    Create a hash representing the current searchable corpus.

    If uploaded documents change, the signature changes and
    the indexes are rebuilt.
    """

    serialized = json.dumps(
        corpus,
        sort_keys=True,
        ensure_ascii=False,
    )

    return hashlib.md5(
        serialized.encode("utf-8")
    ).hexdigest()


# ============================================================
# EMBEDDING MODEL
# ============================================================

def get_embedding_model() -> SentenceTransformer:
    """
    Load SentenceTransformer lazily.

    This prevents the model from loading when FastAPI starts.
    """

    global _embedding_model

    if _embedding_model is None:

        _embedding_model = SentenceTransformer(
            EMBEDDING_MODEL_NAME
        )

    return _embedding_model


# ============================================================
# CHROMA CLIENT
# ============================================================

def get_chroma_collection():
    """
    Return persistent ChromaDB collection.
    """

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_DIR)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={
            "description": "Hybrid retrieval index for document text"
        },
    )

    return collection


# ============================================================
# BUILD BM25 INDEX
# ============================================================

def build_bm25_index(
    corpus: list[dict[str, Any]],
) -> None:
    """
    Build BM25 keyword index.
    """

    global _bm25_index
    global _bm25_documents
    global _bm25_tokenized_documents

    _bm25_documents = corpus

    _bm25_tokenized_documents = [
        tokenize(item["content"])
        for item in corpus
    ]

    if not _bm25_tokenized_documents:

        _bm25_index = None

        return

    _bm25_index = BM25Okapi(
        _bm25_tokenized_documents
    )


# ============================================================
# BUILD CHROMA VECTOR INDEX
# ============================================================

def build_vector_index(
    corpus: list[dict[str, Any]],
) -> None:
    """
    Create/update ChromaDB vector index.
    """

    collection = get_chroma_collection()

    # Clear previous collection contents.
    try:
        existing = collection.get()

        existing_ids = existing.get("ids", [])

        if existing_ids:
            collection.delete(
                ids=existing_ids
            )

    except Exception:
        pass

    if not corpus:
        return

    model = get_embedding_model()

    texts = [
        item["content"]
        for item in corpus
    ]

    ids = [
        item["id"]
        for item in corpus
    ]

    metadatas = []

    for item in corpus:

        metadata = {
            "document": str(
                item.get("document", "")
            ),
            "page": str(
                item.get("page", "")
            ),
            "content_type": str(
                item.get("content_type", "text")
            ),
            "chunk_index": str(
                item.get("chunk_index", 0)
            ),
        }

        metadatas.append(metadata)

    embeddings = model.encode(
        texts,
        show_progress_bar=False,
        normalize_embeddings=True,
    )

    embeddings = embeddings.tolist()

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )


# ============================================================
# BUILD ALL INDEXES
# ============================================================

def build_indexes(
    corpus: list[dict[str, Any]],
    signature: str,
) -> None:
    """
    Build both BM25 and vector indexes.
    """

    global _current_signature

    build_bm25_index(corpus)

    build_vector_index(corpus)

    _current_signature = signature


# ============================================================
# ENSURE INDEX IS READY
# ============================================================

def ensure_indexes() -> list[dict[str, Any]]:
    """
    Make sure retrieval indexes match documents.json.

    If documents were added or changed, indexes are rebuilt.
    """

    documents = load_documents()

    corpus = build_corpus(documents)

    signature = calculate_corpus_signature(
        corpus
    )

    global _current_signature

    if (
        _current_signature != signature
        or _bm25_index is None
    ):

        build_indexes(
            corpus,
            signature,
        )

    return corpus


# ============================================================
# DOCUMENT FILTER
# ============================================================

def filter_by_document(
    corpus: list[dict[str, Any]],
    document_name: str | None,
) -> list[dict[str, Any]]:
    """
    Restrict results to one specific document when requested.
    """

    if not document_name:
        return corpus

    requested = normalize_text(
        document_name
    )

    filtered = []

    for item in corpus:

        current_document = normalize_text(
            str(item.get("document", ""))
        )

        if current_document == requested:

            filtered.append(item)

    return filtered


# ============================================================
# BM25 SEARCH
# ============================================================

def bm25_search(
    query: str,
    corpus: list[dict[str, Any]],
    document_name: str | None = None,
    top_k: int = TOP_K_BM25,
) -> list[dict[str, Any]]:
    """
    Keyword-based BM25 retrieval.
    """

    if not query.strip():
        return []

    global _bm25_index
    global _bm25_documents

    if _bm25_index is None:
        return []

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    scores = _bm25_index.get_scores(
        query_tokens
    )

    scored_items = []

    for index, score in enumerate(scores):

        if index >= len(_bm25_documents):
            continue

        item = _bm25_documents[index]

        if document_name:

            requested = normalize_text(
                document_name
            )

            current_document = normalize_text(
                str(item.get("document", ""))
            )

            if current_document != requested:
                continue

        scored_items.append(
            {
                "item": item,
                "score": float(score),
            }
        )

    scored_items.sort(
        key=lambda x: x["score"],
        reverse=True,
    )

    return scored_items[:top_k]


# ============================================================
# VECTOR SEARCH
# ============================================================

def vector_search(
    query: str,
    document_name: str | None = None,
    top_k: int = TOP_K_VECTOR,
) -> list[dict[str, Any]]:
    """
    Semantic vector search using SentenceTransformer + Chroma.
    """

    if not query.strip():
        return []

    collection = get_chroma_collection()

    try:

        collection_count = collection.count()

    except Exception:

        return []

    if collection_count == 0:
        return []

    model = get_embedding_model()

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
    )

    query_embedding = query_embedding.tolist()

    query_arguments: dict[str, Any] = {
        "query_embeddings": query_embedding,
        "n_results": top_k,
    }

    if document_name:

        query_arguments["where"] = {
            "document": document_name
        }

    try:

        result = collection.query(
            **query_arguments
        )

    except Exception:

        return []

    documents = result.get(
        "documents",
        [[]],
    )

    metadatas = result.get(
        "metadatas",
        [[]],
    )

    distances = result.get(
        "distances",
        [[]],
    )

    if not documents:
        return []

    document_list = documents[0] or []

    metadata_list = (
        metadatas[0]
        if metadatas
        else []
    )

    distance_list = (
        distances[0]
        if distances
        else []
    )

    results = []

    for index, content in enumerate(
        document_list
    ):

        metadata = {}

        if index < len(metadata_list):
            metadata = metadata_list[index] or {}

        distance = 0.0

        if index < len(distance_list):
            try:
                distance = float(
                    distance_list[index]
                )
            except (TypeError, ValueError):
                distance = 0.0

        # Chroma distance is lower when documents
        # are more similar.
        #
        # Convert distance into a simple similarity
        # score where higher is better.
        similarity = 1.0 / (
            1.0 + max(distance, 0.0)
        )

        results.append(
            {
                "document": metadata.get(
                    "document"
                ),
                "page": metadata.get(
                    "page"
                ),
                "content_type": metadata.get(
                    "content_type",
                    "text",
                ),
                "content": content,
                "chunk_index": metadata.get(
                    "chunk_index"
                ),
                "vector_score": similarity,
            }
        )

    return results


# ============================================================
# SCORE NORMALIZATION
# ============================================================

def normalize_scores(
    scores: list[float],
) -> list[float]:
    """
    Min-max normalize scores between 0 and 1.
    """

    if not scores:
        return []

    minimum = min(scores)

    maximum = max(scores)

    if maximum == minimum:

        if maximum > 0:
            return [1.0] * len(scores)

        return [0.0] * len(scores)

    return [
        (score - minimum)
        / (maximum - minimum)
        for score in scores
    ]


# ============================================================
# HYBRID SEARCH
# ============================================================

def hybrid_search(
    query: str,
    document_name: str | None = None,
    top_k: int = TOP_K_FINAL,
) -> list[dict[str, Any]]:
    """
    Hybrid retrieval.

    BM25:
        Good for exact terms such as:
        - email
        - mobile number
        - names
        - technologies
        - company names

    Vector:
        Good for semantic questions such as:
        - How can I contact Amey?
        - What technologies does Amey know?
        - What is his professional background?

    Final score:

        60% semantic similarity
        40% BM25 keyword similarity
    """

    if not query.strip():
        return []

    corpus = ensure_indexes()

    if not corpus:
        return []

    filtered_corpus = filter_by_document(
        corpus,
        document_name,
    )

    if not filtered_corpus:
        return []

    # --------------------------------------------------------
    # BM25 SEARCH
    # --------------------------------------------------------

    bm25_results = bm25_search(
        query=query,
        corpus=filtered_corpus,
        document_name=document_name,
        top_k=TOP_K_BM25,
    )

    # --------------------------------------------------------
    # VECTOR SEARCH
    # --------------------------------------------------------

    vector_results = vector_search(
        query=query,
        document_name=document_name,
        top_k=TOP_K_VECTOR,
    )

    # --------------------------------------------------------
    # COLLECT ALL CANDIDATES
    # --------------------------------------------------------

    candidates: dict[str, dict[str, Any]] = {}

    for result in bm25_results:

        item = result["item"]

        item_id = item.get("id")

        if not item_id:
            continue

        candidates[item_id] = {
            **item,
            "bm25_score": float(
                result["score"]
            ),
            "vector_score": 0.0,
        }

    for result in vector_results:

        document = result.get(
            "document"
        )

        page = result.get(
            "page"
        )

        content = result.get(
            "content",
            "",
        )

        item_id_source = (
            f"{document}|"
            f"{page}|"
            f"{content}"
        )

        item_id = hashlib.md5(
            item_id_source.encode(
                "utf-8"
            )
        ).hexdigest()

        if item_id in candidates:

            candidates[item_id][
                "vector_score"
            ] = float(
                result.get(
                    "vector_score",
                    0.0,
                )
            )

        else:

            candidates[item_id] = {
                "id": item_id,
                "document": document,
                "page": page,
                "content_type": result.get(
                    "content_type",
                    "text",
                ),
                "content": content,
                "chunk_index": result.get(
                    "chunk_index"
                ),
                "bm25_score": 0.0,
                "vector_score": float(
                    result.get(
                        "vector_score",
                        0.0,
                    )
                ),
            }

    if not candidates:
        return []

    # --------------------------------------------------------
    # NORMALIZE BM25 SCORES
    # --------------------------------------------------------

    candidate_list = list(
        candidates.values()
    )

    bm25_scores = [
        float(
            item.get(
                "bm25_score",
                0.0,
            )
        )
        for item in candidate_list
    ]

    vector_scores = [
        float(
            item.get(
                "vector_score",
                0.0,
            )
        )
        for item in candidate_list
    ]

    normalized_bm25 = normalize_scores(
        bm25_scores
    )

    normalized_vector = normalize_scores(
        vector_scores
    )

    # --------------------------------------------------------
    # COMBINE SCORES
    # --------------------------------------------------------

    for index, item in enumerate(
        candidate_list
    ):

        bm25_score = (
            normalized_bm25[index]
        )

        vector_score = (
            normalized_vector[index]
        )

        final_score = (
            BM25_WEIGHT * bm25_score
            + VECTOR_WEIGHT * vector_score
        )

        item["hybrid_score"] = round(
            final_score,
            6,
        )

        item["bm25_score"] = round(
            bm25_score,
            6,
        )

        item["vector_score"] = round(
            vector_score,
            6,
        )

    # --------------------------------------------------------
    # SORT
    # --------------------------------------------------------

    candidate_list.sort(
        key=lambda item: item.get(
            "hybrid_score",
            0.0,
        ),
        reverse=True,
    )

    # --------------------------------------------------------
    # RETURN CLEAN EVIDENCE
    # --------------------------------------------------------

    final_results = []

    for item in candidate_list[:top_k]:

        final_results.append(
            {
                "document": item.get(
                    "document"
                ),
                "page": item.get(
                    "page"
                ),
                "content_type": item.get("content_type", "text"),
                "content": item.get(
                    "content",
                    "",
                ),
                "retrieval_method": "hybrid",
                "hybrid_score": item.get(
                    "hybrid_score",
                    0.0,
                ),
                "bm25_score": item.get(
                    "bm25_score",
                    0.0,
                ),
                "vector_score": item.get(
                    "vector_score",
                    0.0,
                ),
            }
        )

    return final_results


# ============================================================
# SIMPLE PUBLIC FUNCTION
# ============================================================

def search(
    query: str,
    document_name: str | None = None,
    top_k: int = TOP_K_FINAL,
) -> list[dict[str, Any]]:
    """
    Public retrieval function.

    Use this from agent.py.
    """

    try:

        return hybrid_search(
            query=query,
            document_name=document_name,
            top_k=top_k,
        )

    except Exception as exc:

        print(
            f"Hybrid retrieval error: {exc}"
        )

        return []


# ============================================================
# INDEX RESET
# ============================================================

def reset_indexes() -> None:
    """
    Delete the current retrieval indexes.

    Useful during development when changing
    embedding models or retrieval logic.
    """

    global _embedding_model
    global _bm25_index
    global _bm25_documents
    global _bm25_tokenized_documents
    global _current_signature

    _embedding_model = None

    _bm25_index = None

    _bm25_documents = []

    _bm25_tokenized_documents = []

    _current_signature = None

    try:

        client = chromadb.PersistentClient(
            path=str(VECTOR_DB_DIR)
        )

        try:
            client.delete_collection(
                COLLECTION_NAME
            )
        except Exception:
            pass

    except Exception as exc:

        print(
            f"Could not reset ChromaDB: {exc}"
        )