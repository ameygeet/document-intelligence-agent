import logging
import os
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

logger = logging.getLogger(__name__)

load_dotenv()
from agent.document_agent import (
    process_document,
    store_processed_document,
    get_processed_documents,
)

from agent.agent import ask_agent, save_qa_to_excel

from agent.retrieval import reset_indexes

# =========================================================
# FASTAPI APPLICATION
# =========================================================

app = FastAPI(
    title="Document Intelligence Agent",
    description="AI agent for understanding documents",
    version="1.0.0",
)
# Load local-only debugging routes when explicitly enabled
if os.getenv("ENABLE_LOCAL_DEBUG_ROUTES", "false").lower() == "true":
    from local_debug_routes import router as local_debug_router

    app.include_router(local_debug_router)

# =========================================================
# REQUEST MODELS
# =========================================================

class QuestionRequest(BaseModel):
    question: str


# =========================================================
# CONFIGURATION
# =========================================================

DOCUMENTS_DIR = Path("documents")
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
UPLOAD_CHUNK_SIZE = 1024 * 1024      # 1 MB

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
    # Save upload safely
    # -----------------------------------------------------

    stored_filename = f"{uuid4().hex}{file_extension}"
    destination = DOCUMENTS_DIR / stored_filename
    total_bytes = 0

    try:
        with destination.open("xb") as output_file:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE)

                if not chunk:
                    break

                total_bytes += len(chunk)

                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 15 MB upload limit.",
                    )

                output_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

    except HTTPException:
        destination.unlink(missing_ok=True)
        raise

    except Exception:
        destination.unlink(missing_ok=True)
        logger.exception("Failed to save uploaded document")

        raise HTTPException(
            status_code=500,
            detail="Failed to save the uploaded document.",
        )

    finally:
        await file.close()


    # -----------------------------------------------------
    # Process document
    # -----------------------------------------------------

    try:
        processed_document = process_document(
            destination,
            original_filename=original_filename,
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

    except Exception:
        logger.exception("Document processing failed")

        raise HTTPException(
        status_code=500,
        detail="Document processing failed. Check server logs.",
    )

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
    except Exception:
        logger.exception("Failed to store processed document")

        raise HTTPException(
            status_code=500,
            detail="Document was processed but could not be saved.",
        )

    # -----------------------------------------------------
    # Return result
    # -----------------------------------------------------

    return {
        "message": "Document uploaded and processed successfully.",
        "original_filename": original_filename,
        "stored_filename": destination.name,
        "document": processed_document.get("document"),
        "file_type": processed_document.get("file_type"),
        "evidence_count": processed_document.get("evidence_count", 0),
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
