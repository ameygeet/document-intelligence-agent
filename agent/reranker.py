from __future__ import annotations

from typing import Any

from sentence_transformers import CrossEncoder


# ============================================================
# CONFIGURATION
# ============================================================

RERANKER_MODEL_NAME = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

DEFAULT_TOP_K = 3


# ============================================================
# GLOBAL MODEL
# ============================================================

_reranker_model: CrossEncoder | None = None


# ============================================================
# LOAD RERANKER
# ============================================================

def get_reranker_model() -> CrossEncoder:
    """
    Load the CrossEncoder model lazily.

    The model is loaded only when reranking
    is actually required.
    """

    global _reranker_model

    if _reranker_model is None:

        _reranker_model = CrossEncoder(
            RERANKER_MODEL_NAME
        )

    return _reranker_model


# ============================================================
# RERANK
# ============================================================

def rerank_results(
    query: str,
    results: list[dict[str, Any]],
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """
    Rerank retrieved document chunks using
    a CrossEncoder.

    Parameters
    ----------
    query:
        User's question.

    results:
        Results returned by hybrid retrieval.

    top_k:
        Number of final results to return.

    Returns
    -------
    list[dict]
        Reranked evidence.
    """

    if not query or not query.strip():
        return []

    if not results:
        return []

    # --------------------------------------------------------
    # Remove invalid results
    # --------------------------------------------------------

    valid_results = []

    for result in results:

        if not isinstance(result, dict):
            continue

        content = result.get(
            "content",
            ""
        )

        if not isinstance(content, str):
            continue

        if not content.strip():
            continue

        valid_results.append(result)

    if not valid_results:
        return []

    # --------------------------------------------------------
    # Load CrossEncoder
    # --------------------------------------------------------

    model = get_reranker_model()

    # --------------------------------------------------------
    # Create query-document pairs
    # --------------------------------------------------------

    pairs = []

    for result in valid_results:

        content = result.get(
            "content",
            ""
        )

        pairs.append(
            [
                query,
                content,
            ]
        )

    # --------------------------------------------------------
    # Calculate relevance scores
    # --------------------------------------------------------

    scores = model.predict(
        pairs
    )

    # --------------------------------------------------------
    # Add reranker score
    # --------------------------------------------------------

    reranked_results = []

    for result, score in zip(
        valid_results,
        scores
    ):

        updated_result = dict(
            result
        )

        updated_result[
            "reranker_score"
        ] = float(score)

        updated_result[
            "retrieval_method"
        ] = "hybrid+reranker"

        reranked_results.append(
            updated_result
        )

    # --------------------------------------------------------
    # Sort by CrossEncoder score
    # --------------------------------------------------------

    reranked_results.sort(
        key=lambda item: item.get(
            "reranker_score",
            float("-inf")
        ),
        reverse=True,
    )

    # --------------------------------------------------------
    # Return best results
    # --------------------------------------------------------

    return reranked_results[
        :top_k
    ]