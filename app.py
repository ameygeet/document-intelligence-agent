from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel


from agent.document_agent import (
    process_document,
    store_processed_document,
    get_processed_documents,
)


from agent.agent import ask_agent, save_qa_to_excel

from agent.retrieval import (
    reset_indexes,
    bm25_search,
    vector_search,
    hybrid_search,
    ensure_indexes,
)


# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Document Intelligence Agent",
    description="AI agent for understanding documents",
    version="1.0.0",
)


# =========================================================
# REQUEST MODELS
# =========================================================

class QuestionRequest(BaseModel):
    question: str


# =========================================================
# CONFIGURATION
# =========================================================

DOCUMENTS_DIR = Path("documents")

DOCUMENTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".jpg",
    ".jpeg",
    ".png",
}


# =========================================================
# HOME
# =========================================================

@app.get("/")
def home():

    return {
        "message": "Document Intelligence Agent API is running"
    }


# =========================================================
# HEALTH CHECK
# =========================================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


# =========================================================
# DOCUMENT UPLOAD
# =========================================================

@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
):
    """
    Upload and process a document.

    Supported:
    - PDF
    - DOCX
    - JPG
    - JPEG
    - PNG
    """

    # -----------------------------------------------------
    # Validate filename
    # -----------------------------------------------------

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="No file was provided.",
        )


    # -----------------------------------------------------
    # Validate extension
    # -----------------------------------------------------

    original_filename = Path(
        file.filename
    ).name

    file_extension = Path(
        original_filename
    ).suffix.lower()


    if file_extension not in ALLOWED_EXTENSIONS:

        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type: {file_extension}. "
                "Allowed types: PDF, DOCX, JPG, JPEG, PNG."
            ),
        )


    # -----------------------------------------------------
    # Save uploaded file
    # -----------------------------------------------------

    destination = (
        DOCUMENTS_DIR /
        original_filename
    )


    try:

        file_content = await file.read()

        if not file_content:

            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )


        destination.write_bytes(
            file_content
        )


    except HTTPException:
        raise


    except Exception as exc:

        import traceback

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=(
                f"Failed to save the uploaded file: "
                f"{str(exc)}"
            ),
        ) from exc


    finally:

        await file.close()


    # -----------------------------------------------------
    # Process document
    # -----------------------------------------------------

    try:

        processed_document = process_document(
            destination
        )


    except FileNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc


    except ValueError as exc:

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc


    except RuntimeError as exc:

        import traceback

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc


    except Exception as exc:

        import traceback

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=(
                f"Unexpected document processing error: "
                f"{str(exc)}"
            ),
        ) from exc


    # -----------------------------------------------------
    # Validate processed document
    # -----------------------------------------------------

    if not isinstance(processed_document, dict):

        raise HTTPException(
            status_code=500,
            detail=(
                "Document processing returned an invalid "
                "result. Expected a dictionary."
            ),
        )


    # -----------------------------------------------------
    # Store processed document
    # -----------------------------------------------------

    try:

        store_processed_document(
            processed_document
        )


    except Exception as exc:

        import traceback

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=(
                f"Document was processed but could not "
                f"be saved to the document store: {str(exc)}"
            ),
        ) from exc


    # -----------------------------------------------------
    # Return result
    # -----------------------------------------------------

    return {
        "message": "Document uploaded and processed successfully.",
        "document": processed_document.get(
            "document"
        ),
        "file_type": processed_document.get(
            "file_type"
        ),
        "evidence_count": processed_document.get(
            "evidence_count",
            0,
        ),
    }


# =========================================================
# LIST PROCESSED DOCUMENTS
# =========================================================

@app.get("/documents")
def list_documents():

    try:

        documents = get_processed_documents()

        if documents is None:
            documents = []

        if not isinstance(documents, list):
            documents = []

        return {
            "count": len(documents),
            "documents": documents,
        }

    except Exception as exc:

        import traceback

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Could not load documents: {str(exc)}",
        ) from exc


# =========================================================
# RESET RETRIEVAL
# =========================================================

@app.post("/reset-retrieval")
def reset_retrieval():

    try:

        reset_indexes()

        return {
            "message": "Retrieval indexes reset successfully."
        }

    except Exception as exc:

        import traceback

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Could not reset retrieval indexes: {str(exc)}",
        ) from exc


# =========================================================
# DEBUG RETRIEVAL
# =========================================================

@app.get("/debug-retrieval")
def debug_retrieval(query: str):

    try:

        corpus = ensure_indexes()


        bm25_results = bm25_search(
            query=query,
            corpus=corpus,
            top_k=20,
        )


        vector_results = vector_search(
            query=query,
            top_k=20,
        )


        hybrid_results = hybrid_search(
            query=query,
            top_k=15,
        )


        # -------------------------------------------------
        # Safely format BM25 results
        # -------------------------------------------------

        formatted_bm25 = []

        for item in bm25_results or []:

            if not isinstance(item, dict):
                continue

            nested_item = item.get("item")

            if not isinstance(nested_item, dict):
                nested_item = {}

            formatted_bm25.append(
                {
                    "document": nested_item.get(
                        "document"
                    ),
                    "page": nested_item.get(
                        "page"
                    ),
                    "content": nested_item.get(
                        "content"
                    ),
                    "score": item.get(
                        "score"
                    ),
                }
            )


        return {
            "query": query,

            "bm25_count": len(
                bm25_results or []
            ),

            "bm25_results": formatted_bm25,

            "vector_count": len(
                vector_results or []
            ),

            "vector_results": (
                vector_results or []
            ),

            "hybrid_count": len(
                hybrid_results or []
            ),

            "hybrid_results": (
                hybrid_results or []
            ),
        }


    except Exception as exc:

        import traceback

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Retrieval debug error: {str(exc)}",
        ) from exc


# =========================================================
# ASK AGENT
# =========================================================

@app.post("/ask")
def ask_question(
    request: QuestionRequest
):

    # -----------------------------------------------------
    # Validate request
    # -----------------------------------------------------

    if request is None:

        raise HTTPException(
            status_code=400,
            detail="Request body is required.",
        )


    question = request.question

    if question is None:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be null.",
        )


    question = str(question).strip()


    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty.",
        )


    # -----------------------------------------------------
    # ASK AGENT
    # -----------------------------------------------------

    try:

        print()
        print("=" * 70)
        print("DOCUMENT INTELLIGENCE AGENT")
        print("=" * 70)
        print(
            f"Question: {question}"
        )
        print("=" * 70)


        # -------------------------------------------------
        # STEP 1
        # Ask the actual agent
        # -------------------------------------------------

        result = ask_agent(
            question
        )


        # -------------------------------------------------
        # IMPORTANT VALIDATION
        # -------------------------------------------------

        if result is None:

            raise RuntimeError(
                "ask_agent() returned None. "
                "The error is inside agent.py / ask_agent()."
            )


        if not isinstance(result, dict):

            raise RuntimeError(
                "ask_agent() returned an invalid result. "
                f"Expected dict, got {type(result).__name__}."
            )


        # -------------------------------------------------
        # STEP 2
        # Get final answer
        # -------------------------------------------------

        answer = result.get(
            "answer"
        )


        if answer is None:

            answer = (
                "The agent did not return an answer."
            )


        answer = str(answer)


        # -------------------------------------------------
        # STEP 3
        # Get tools used safely
        # -------------------------------------------------

        tool_used = result.get(
            "tool_used",
            [],
        )


        if tool_used is None:

            tool_used = []


        if not isinstance(
            tool_used,
            list,
        ):

            tool_used = [
                str(tool_used)
            ]


        # -------------------------------------------------
        # STEP 4
        # Get evidence safely
        # -------------------------------------------------

        evidence = result.get(
            "evidence",
            [],
        )


        if evidence is None:

            evidence = []


        if not isinstance(
            evidence,
            list,
        ):

            evidence = []


        # -------------------------------------------------
        # STEP 5
        # Save ONLY question + answer
        # -------------------------------------------------

        excel_saved = False
        excel_error = None

        try:
            save_qa_to_excel(
                question=question,
                answer=answer,
            )
            excel_saved = True

        except Exception as exc:
            excel_error = str(exc)

            print("WARNING: Excel save failed:")
            print(excel_error)

            import traceback
            traceback.print_exc()

        # -------------------------------------------------
        # STEP 6
        # Return final response
        # -------------------------------------------------

        
        response = {
            "question": question,
            "answer": answer,
            "tool_used": tool_used,
            "evidence": evidence,
            "excel_saved": excel_saved,
        }

        if excel_error:
            response["excel_error"] = excel_error

        for key in (
            "plan",
            "execution_trace",
            "review",
            "review_status",
        ):
            if key in result:
                response[key] = result[key]

        print()
        print("=" * 70)
        print("AGENT RESPONSE")
        print("=" * 70)
        print(
            f"Answer: {answer}"
        )
        print(
            f"Tools: {tool_used}"
        )
        print(
            f"Evidence count: {len(evidence)}"
        )
        print("=" * 70)
        print()


        return response


    except HTTPException:

        raise


    except Exception as exc:

        # -------------------------------------------------
        # THIS IS THE IMPORTANT DEBUGGING PART
        # -------------------------------------------------

        import traceback

        print()
        print("=" * 70)
        print("!!! AGENT ERROR !!!")
        print("=" * 70)

        print(
            f"Question: {question}"
        )

        print(
            f"Error type: {type(exc).__name__}"
        )

        print(
            f"Error message: {str(exc)}"
        )

        print("=" * 70)

        traceback.print_exc()

        print("=" * 70)
        print()


        raise HTTPException(
            status_code=500,
            detail=(
                f"Agent error: "
                f"{type(exc).__name__}: "
                f"{str(exc)}"
            ),
        ) from exc


# =========================================================
# DEBUG TABLES
# =========================================================

@app.get("/debug-tables")
def debug_tables():

    try:

        documents = get_processed_documents()

        if documents is None:
            documents = []


        output = []


        for document in documents:

            if not isinstance(
                document,
                dict,
            ):
                continue


            evidence_list = document.get(
                "evidence",
                [],
            )


            if not isinstance(
                evidence_list,
                list,
            ):
                continue


            for evidence in evidence_list:

                if not isinstance(
                    evidence,
                    dict,
                ):
                    continue


                if evidence.get(
                    "content_type"
                ) == "table":

                    output.append(
                        {
                            "document": evidence.get(
                                "document"
                            ),
                            "page": evidence.get(
                                "page"
                            ),
                            "content_type": evidence.get(
                                "content_type"
                            ),
                            "content": evidence.get(
                                "content"
                            ),
                        }
                    )


        return {
            "table_count": len(output),
            "tables": output[:10],
        }


    except Exception as exc:

        import traceback

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Table debug error: {str(exc)}",
        ) from exc


# =========================================================
# DEBUG PASSPORT
# =========================================================

@app.get("/debug/passport")
def debug_passport():

    try:

        documents = get_processed_documents()

        if documents is None:
            documents = []


        for document in documents:

            if not isinstance(
                document,
                dict,
            ):
                continue


            document_name = str(
                document.get(
                    "document",
                    ""
                )
            ).strip()


            if document_name == "nikhil_passport (1).pdf":

                return {
                    "document": document.get(
                        "document"
                    ),
                    "document_type": document.get(
                        "document_type"
                    ),
                    "evidence": document.get(
                        "evidence",
                        [],
                    ),
                }


        return {
            "error": "nikhil_passport (1).pdf not found"
        }


    except Exception as exc:

        import traceback

        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=f"Passport debug error: {str(exc)}",
        ) from exc


# =========================================================
# DEBUG VISION PASSPORT
# =========================================================

@app.get("/debug/vision-passport")
def debug_vision_passport():

    from pathlib import Path

    from PIL import Image

    import fitz


    passport_path = Path(
        "documents/nikhil_passport (1).pdf"
    )


    if not passport_path.exists():

        return {
            "error": "Passport file not found"
        }


    pdf = fitz.open(
        passport_path
    )


    try:

        page = pdf[0]


        pixmap = page.get_pixmap(
            matrix=fitz.Matrix(4, 4),
            alpha=False,
        )


        image = Image.frombytes(
            "RGB",
            [
                pixmap.width,
                pixmap.height,
            ],
            pixmap.samples,
        )


        from agent.document_agent import (
            vision_extract_document
        )


        result = vision_extract_document(
            image=image,
            document_name=passport_path.name,
            page=1,
            passport_mode=True,
        )


        return {
            "vision_enabled": True,
            "model": "qwen/qwen3.8-27b",
            "result": result,
        }


    except Exception as exc:

        import traceback

        traceback.print_exc()

        return {
            "vision_enabled": False,
            "error": str(exc),
        }


    finally:

        pdf.close()