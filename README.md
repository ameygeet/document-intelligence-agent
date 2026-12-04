# Document Intelligence Agent

An AI-powered document intelligence application built with **Python, FastAPI, OCR, RAG, and Groq LLMs**. It processes PDFs, Word documents, and images, extracts information from text, scanned pages, tables, and visual content, and answers natural-language questions using document-based evidence.

## Features

- **Multi-format document processing:** Supports PDF, DOCX, JPG, JPEG, and PNG files.
- **Text extraction:** Extracts selectable text from digital documents.
- **OCR processing:** Uses Tesseract OCR to extract text from scanned documents and images.
- **Vision-based extraction:** Uses Groq vision models as a fallback for visual document analysis.
- **Structured field extraction:** Identifies fields such as names, nationality, dates of birth, and document details.
- **Table extraction:** Extracts and normalizes tabular information from PDF documents.
- **Hybrid RAG retrieval:** Combines BM25 keyword search with ChromaDB vector search.
- **Semantic reranking:** Uses a Sentence Transformers CrossEncoder to improve retrieval relevance.
- **Agentic question answering:** Uses an LLM agent to select and execute relevant document-search tools.
- **Evidence-based answers:** Returns supporting evidence and execution details with generated answers.
- **Sensitive information masking:** Masks selected sensitive values before returning external responses.
- **Excel export:** Saves question-and-answer history to an Excel workbook.
- **FastAPI interface:** Provides REST API endpoints and interactive API documentation.

## Architecture

### Document Processing and Question Answering Workflow

```mermaid
flowchart TD
    A["User uploads a document"] --> B["Document Processing"]

    B --> C["Text Extraction"]
    B --> D["OCR Processing"]
    B --> E["Table Extraction"]
    B --> F["Vision Analysis"]

    C --> G["Store Extracted Information"]
    D --> G
    E --> G
    F --> G

    G --> H["Create Search Indexes"]
    H --> I["BM25 Keyword Search"]
    H --> J["Vector Search"]

    K["User asks a question"] --> L["Question Planning"]
    L --> M["Supervisor Routing"]
    M --> N["AI Agent"]

    N --> O["Select Search Tools"]
    O --> P["Retrieve Relevant Evidence"]
    I --> P
    J --> P

    P --> Q{"Is evidence sufficient?"}
    Q -->|No| O
    Q -->|Yes| R["Generate Answer"]

    R --> S["Verify Evidence"]
    S --> T["Review Answer"]
    T --> U["Mask Sensitive Information"]
    U --> V["Return Answer with Evidence"]
    V --> W["Save Q&A to Excel"]
```

### Agent workflow

The application uses a single LLM-driven document intelligence agent supported by multiple tools and an orchestration layer.

1. **Question planning:** Creates an inspectable plan based on the user's question.
2. **Supervisor routing:** Classifies the task and identifies relevant agent roles.
3. **Tool selection:** The LLM selects appropriate tools based on the question.
4. **Document retrieval:** Searches text, tables, OCR content, structured fields, or visual evidence.
5. **Evidence evaluation:** Collects and filters relevant evidence. Additional tools can be called when more evidence is needed.
6. **Answer generation:** Generates an answer using retrieved document information.
7. **Evidence verification:** Checks the answer against the original evidence.
8. **Answer review:** Applies rule-based checks and reconciles the result with the evidence contract.
9. **Sensitive data masking:** Masks selected sensitive values in the returned answer, evidence, and execution trace.
10. **Excel logging:** Saves the question and answer to an Excel workbook.

**Note:** The answer review uses rule-based checks. It is not an independent guarantee of factual correctness.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Backend API | FastAPI, Uvicorn |
| LLM provider | Groq API |
| Agent orchestration | Custom Python orchestration |
| Document processing | PyMuPDF, python-docx |
| OCR | Tesseract, pytesseract |
| Table extraction | pdfplumber |
| Image processing | Pillow |
| Embeddings | Sentence Transformers |
| Vector database | ChromaDB |
| Keyword retrieval | BM25, rank-bm25 |
| Reranking | CrossEncoder |
| Data processing | Pandas |
| Excel export | OpenPyXL |
| Configuration | python-dotenv |
| Automated testing | Pytest |

## Project Structure

```text
document_intelligence_agent/
│
├── agent/
│   ├── agent.py
│   ├── document_agent.py
│   ├── orchestration.py
│   ├── reranker.py
│   └── retrieval.py
│
├── tests/
│   ├── test_evidence_filter.py
│   └── test_orchestration.py
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

Runtime directories such as `documents/`, `data/`, and generated Excel files are created or used by the application and are excluded from source control where appropriate.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/document-intelligence-agent.git
cd document-intelligence-agent
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Python dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install Tesseract OCR

Tesseract must be installed separately because it is an external system application.

- Windows: Install Tesseract OCR and note its executable location.
- Linux: Install Tesseract using your distribution's package manager.
- macOS: Install Tesseract using Homebrew.

Verify installation:

```bash
tesseract --version
```

### 5. Configure environment variables

Create your local `.env` file from the example.

**Windows PowerShell:**

```powershell
Copy-Item .env.example .env
```

**Linux/macOS:**

```bash
cp .env.example .env
```

Open `.env` and configure:

```dotenv
GROQ_API_KEY=your_actual_groq_api_key

ENABLE_VISION_FALLBACK=true

GROQ_VISION_MODEL=qwen/qwen3.8-27b

GROQ_AGENT_MODEL=openai/gpt-oss-20b

GROQ_FINAL_MODEL=openai/gpt-oss-120b

TESSERACT_CMD=

ENABLE_LOCAL_DEBUG_ROUTES=false
```

Get your Groq API key from:

https://console.groq.com/keys

Use model IDs currently supported by your Groq account. The example model IDs may need updating.

For Windows installations where Tesseract is not available through PATH, configure its executable path:

```dotenv
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

Never commit your actual `.env` file or API keys to GitHub.

## Running the Application

Start the FastAPI server from the project root:

```bash
uvicorn app:app --reload
```

The application will be available at:

```text
http://127.0.0.1:8000
```

### API documentation

FastAPI provides interactive Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

ReDoc documentation:

```text
http://127.0.0.1:8000/redoc
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Check application status |
| GET | `/health` | Health check |
| POST | `/upload` | Upload and process a document |
| GET | `/documents` | Retrieve processed documents |
| POST | `/ask` | Ask a question about uploaded documents |
| POST | `/reset-retrieval` | Reset retrieval indexes |

### 1. Health check

**Request:**

```http
GET /health
```

**Example response:**

```json
{
  "status": "healthy"
}
```

### 2. Upload a document

**Request:**

```http
POST /upload
```

Use multipart form data with the field name `file`.

Supported formats:

- PDF
- DOCX
- JPG
- JPEG
- PNG

Maximum upload size: 15 MB.

**Example using cURL:**

```bash
curl -X POST "http://127.0.0.1:8000/upload" \
  -F "file=@sample.pdf"
```

The response includes the original filename, stored filename, document information, file type, and evidence count.

### 3. List processed documents

**Request:**

```http
GET /documents
```

Returns the number of processed documents and their stored information.

### 4. Ask a question

**Request:**

```http
POST /ask
```

**Example request:**

```json
{
  "question": "What is the nationality mentioned in the uploaded document?"
}
```

**Example response structure:**

```json
{
  "question": "What is the nationality mentioned in the uploaded document?",
  "answer": "The nationality is Indian.",
  "tool_used": [
    "search_structured_fields"
  ],
  "evidence": [],
  "excel_saved": true
}
```

The example is illustrative. Actual evidence and tool names depend on the uploaded document and question.

### 5. Reset retrieval indexes

**Request:**

```http
POST /reset-retrieval
```

Resets the retrieval indexes so they can be rebuilt.

Use this endpoint carefully because it changes the retrieval state.

## Running Automated Tests

Run all tests from the project root:

```bash
python -m pytest -v
```

Run a specific test file:

```bash
python -m pytest tests/test_orchestration.py -v
```

```bash
python -m pytest tests/test_evidence_filter.py -v
```

The current test suite covers question planning, orchestration review behaviour, and evidence filtering.

## Configuration and Security Notes

- Keep API keys and private credentials in `.env`.
- Never upload passports, Aadhaar documents, resumes, or other private documents to a public GitHub repository.
- Runtime document storage and vector database files should remain outside source control.
- Local-only debugging endpoints are disabled by default and are not included in the public application routes.
- The current API does not provide built-in user authentication or per-user document isolation. Do not expose it publicly without implementing appropriate authentication, authorization, and access controls.
- The `/documents` endpoint can expose processed document information. Protect it before deploying the application.
- The `/reset-retrieval` endpoint changes application data and should be protected in a deployed environment.

## Future Improvements

- User authentication and document-level access control.
- Improved document-level metadata filtering.
- Streaming responses.
- More comprehensive automated tests.
- Retrieval evaluation and answer-quality metrics.
- Production deployment with monitoring and logging.
- Improved handling of complex scanned tables and document layouts.

## Author

**Amey Geet**

GitHub: https://github.com/ameygeet

LinkedIn: https://www.linkedin.com/in/ameygeet

---

*Built as a hands-on project exploring document intelligence, retrieval-augmented generation, OCR, and agentic AI workflows.*