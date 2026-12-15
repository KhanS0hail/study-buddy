# Complete Technical Architecture and Implementation Documentation: Study Buddy RAG Platform

---

## 1. Executive Summary

**Study Buddy** is a document-isolated Retrieval-Augmented Generation (RAG) web platform. Users can upload PDF documents, extract and chunk document text, generate dense vector embeddings, persist vectors locally, and query individual documents using Large Language Models (LLMs)—specifically **Groq (`openai/gpt-oss-120b` by default, configurable via `GROQ_MODEL`)** with **Google Gemini (`gemma-4-31b-it`)** as a fallback when no Groq key is configured.

The project is structured as a single-folder unified web application where **FastAPI** serves both the RESTful API endpoints and the single-page React frontend interface on one port.

### Core Architectural Highlights
* **Zero-Build Single-Page Application (SPA):** The frontend loads React 18, ReactDOM 18, Babel Standalone, Axios, Marked, and DOMPurify via CDN, eliminating Node.js/Vite build tooling.
* **Unified Single-Port Serving with Explicit Asset Whitelisting:** FastAPI handles all `/api/*` and `/health` routes and serves only `index.html` (`GET /`) and `style.css` (`GET /style.css`) via `FileResponse`, keeping backend Python modules, `.env`, and `vector_store.pkl` inaccessible over HTTP.
* **Document-Isolated Vector Store:** A lightweight, thread-safe, in-memory vector store (`SimpleVectorStore`) using NumPy cosine similarity and filename-based metadata filtering so queries only retrieve chunks from the active document.
* **Atomic Binary Persistence:** Vector embeddings are normalized from protobuf containers into plain Python `list[float]` values and saved atomically via temporary file + `fsync` + `os.replace` (`vector_store.pkl`).
* **Sanitized Rich Markdown Rendering:** Bot responses are parsed with `marked` (GFM + line breaks) and sanitized with `DOMPurify` so tables, bold text, lists, and code blocks render cleanly in the chat UI.

---

## 2. Project Overview

### Purpose & Objectives
The platform helps students and researchers analyze technical PDFs (textbooks, research papers, reports) through interactive Q&A grounded strictly in the retrieved context of a chosen document, minimizing LLM hallucinations.

### Input & Output Specifications
* **Primary Inputs:**
  * PDF files (`application/pdf`, maximum size: 10 MB).
  * User question payloads (`{"question": str, "filename": Optional[str]}`).
  * Runtime environment variables (`GOOGLE_API_KEY`, `GROQ_API_KEY`, optional `GROQ_MODEL`).
* **Primary Outputs:**
  * Document metadata records (`id`, `name`, `size`, `num_chunks`).
  * RAG-generated Markdown answers (`{"answer": str}`).
  * Persisted vector store (`vector_store.pkl`).

---

## 3. Technology Stack

| Layer | Technology | Version / Model | Purpose / Role |
| :--- | :--- | :--- | :--- |
| **Language** | Python | `3.11.9` (pinned via `.python-version`) | Backend API, PDF processing, vector search, RAG chain |
| **Language** | JavaScript (ES6+ / JSX) | Browser runtime | React UI state and component rendering (Babel-compiled) |
| **Language** | HTML5 / CSS3 | — | Page structure, CSS variables, light/dark themes, animations |
| **Web Framework** | FastAPI | `fastapi` (`0.140.0` in local `venv`) | REST API routing, validation, and static file responses |
| **Multipart Parsing** | `python-multipart` | Listed in `requirements.txt` | Required by FastAPI for `UploadFile = File(...)` form uploads |
| **ASGI Server** | Uvicorn | `uvicorn` (`0.51.0` in local `venv`) | Asynchronous HTTP server |
| **PDF Extraction** | PyPDF | `pypdf` (`6.14.2` in local `venv`) | In-memory byte-stream PDF page text extraction |
| **RAG Orchestration** | LangChain | `langchain`, `langchain-community`, `langchain-core==0.1.53` | Prompt templating, `RecursiveCharacterTextSplitter`, `RetrievalQA` |
| **Primary LLM** | Groq (`ChatGroq`) | `langchain-groq==0.1.5`, default `openai/gpt-oss-120b` | Fast cloud inference when `GROQ_API_KEY` is present |
| **Fallback LLM** | Google GenAI (`ChatGoogleGenerativeAI`) | `langchain-google-genai`, `gemma-4-31b-it` | Fallback chat model when `GROQ_API_KEY` is absent |
| **Embedding Model** | Google Generative AI | `models/gemini-embedding-001` | Dense semantic embeddings for chunks and queries |
| **Vector Math** | NumPy | `numpy` (`1.26.4` in local `venv`) | Dot product, Euclidean norms, cosine similarity, top-$k$ sorting |
| **Persistence** | `pickle` + `os` + `threading` | Python Standard Library | Thread-locked atomic serialization (`vector_store.pkl`) |
| **Config** | `python-dotenv` | `python-dotenv` | Loads `.env` variables at startup and LLM initialization |
| **Frontend Libraries** | React 18, Babel, Axios, Marked, DOMPurify | CDN | UI rendering, HTTP requests, sanitized GFM Markdown rendering |
| **Cloud Deployment** | Render | `render.yaml` | Free-tier web service deployment blueprint |

---

## 4. End-to-End System Architecture

```text
[ User Browser (index.html + style.css + React 18 + Marked/DOMPurify) ]
                    │
                    ├── GET / , GET /style.css (UI Assets)
                    ├── GET /health (API Status Badge)
                    ├── GET /api/documents/ , DELETE /api/documents/{filename}
                    ├── POST /api/documents/upload (Multipart PDF)
                    └── POST /api/chat/ ({"question", "filename"})
                    │
                    ▼
[ FastAPI Server (app.py) ]
                    │
       ┌────────────┴─────────────────────────────┐
       ▼                                          ▼
[ PDF Ingestion Pipeline ]              [ RAG Retrieval Pipeline ]
       │                                          │
       ├─ Validate PDF MIME, size <= 10MB         ├─ Load Store (_store_lock)
       ├─ pdf_parser.extract_text_from_pdf()      │   (vector_db.py / vector_store.pkl)
       ├─ Reject empty / scanned PDFs (400)       │
       ├─ pdf_parser.chunk_text(1000, 200)        ├─ SimpleRetriever (k=5, filename)
       ├─ GoogleGenerativeAIEmbeddings            │    ├─ Embed query (float list)
       │   (models/gemini-embedding-001)          │    └─ NumPy Cosine Similarity
       ├─ Convert protobuf -> list[float]         │
       └─ Atomic save (.tmp + fsync + replace)    ▼
                                        [ LLM Orchestration (rag_chain.py) ]
                                                  │
                                                  ├─ RetrievalQA (chain_type="stuff")
                                                  ├─ Primary: ChatGroq (GROQ_MODEL /
                                                  │           openai/gpt-oss-120b)
                                                  ├─ Fallback: ChatGoogleGenerativeAI
                                                  │            (gemma-4-31b-it)
                                                  └─ Strip <think>...</think> blocks
                                                  │
                                                  ▼
                                        [ JSON Response -> Sanitized Markdown UI ]
```

### Detailed Pipelines

#### Document Ingestion Pipeline
1. Client sends a multipart `POST /api/documents/upload` request.
2. [`upload_document`](file:///Users/sohail/Documents/GitHub/study-buddy/app.py#L62-L106) checks `file.content_type == "application/pdf"`, checks `file.size` (if provided), reads `file_bytes`, and validates `len(file_bytes) <= MAX_FILE_SIZE` (proxy-safe fallback if `file.size` is `None`).
3. [`extract_text_from_pdf`](file:///Users/sohail/Documents/GitHub/study-buddy/pdf_parser.py#L8-L24) parses pages using `pypdf.PdfReader(BytesIO(file_bytes))`. Blank/scanned PDFs with no extractable text return HTTP `400`.
4. [`chunk_text`](file:///Users/sohail/Documents/GitHub/study-buddy/pdf_parser.py#L26-L42) splits text using `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`).
5. [`SimpleVectorStore.add_texts`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L38-L48) calls `embed_documents(texts)` via `models/gemini-embedding-001`, converts each protobuf embedding into `list[float]`, and appends texts, embeddings, and `{"filename", "size"}` metadata.
6. [`save_vector_store`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L103-L127) acquires `_store_lock`, writes to `vector_store.pkl.tmp`, calls `flush()` + `os.fsync()`, and atomically replaces `vector_store.pkl` via `os.replace`.

#### Query & Retrieval Pipeline
1. Client sends `POST /api/chat/` with `{"question": "...", "filename": "doc.pdf"}`.
2. [`generate_rag_answer`](file:///Users/sohail/Documents/GitHub/study-buddy/rag_chain.py#L27-L65) loads the store and instantiates [`SimpleRetriever`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L76-L84) with `k=5` and `filename` isolation.
3. [`SimpleVectorStore.similarity_search`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L50-L75) embeds the query, filters stored chunks by `filename`, computes cosine similarity via NumPy, and returns the top `5` `Document` objects.
4. `RetrievalQA` (`chain_type="stuff"`) injects the context and question into the prompt template and invokes [`get_llm()`](file:///Users/sohail/Documents/GitHub/study-buddy/rag_chain.py#L13-L25).
5. List-formatted reasoning outputs (if any) are unwrapped and any `<think>...</think>` blocks are stripped before returning `{"answer": ...}`.

---

## 5. Complete Directory and File Structure

```text
study-buddy/
├── .env                  # Local runtime secrets (ignored by git; not committed)
├── .env.example          # Template documenting required & optional env vars
├── .gitignore            # Excludes .DS_Store, __pycache__/, venv/, .env, vector_store.pkl
├── .python-version       # Pins Python 3.11.9 for cloud builds (Render)
├── DOCUMENTATION.md      # Complete technical architecture & implementation documentation
├── README.md             # Project overview and quickstart guide
├── app.py                # FastAPI entrypoint, API endpoints, and UI file routes
├── index.html            # React 18 SPA frontend + Marked/DOMPurify Markdown rendering
├── pdf_parser.py         # PDF text extraction (pypdf) & recursive character chunking
├── rag_chain.py          # Groq / Gemini LLM selection & RetrievalQA orchestration
├── render.yaml           # Render Blueprint config (free tier web service)
├── requirements.txt      # Python dependencies
├── style.css             # Responsive UI styles, dark/light themes, Markdown styles
├── vector_db.py          # SimpleVectorStore, SimpleRetriever, atomic pickle persistence
└── vector_store.pkl      # Local persisted vector store (runtime-generated, gitignored)
```

*(Note: `venv/` and `.git/` also exist locally but are excluded from source tracking.)*

---

## 6. File-by-File Technical Analysis

### 6.1 [`app.py`](file:///Users/sohail/Documents/GitHub/study-buddy/app.py)

#### Purpose
Application entry point. Configures FastAPI, CORS middleware, document upload/list/delete endpoints, chat endpoint, health endpoint, and explicit static UI file routes.

#### Imports
* **Standard Library:** `logging`, `os`, `typing.Optional`.
* **Third-Party:** `fastapi` (`FastAPI`, `File`, `UploadFile`, `HTTPException`), `fastapi.middleware.cors.CORSMiddleware`, `fastapi.responses.FileResponse`, `pydantic.BaseModel`, `dotenv.load_dotenv`.
* **Project-Local:** `pdf_parser` (`extract_text_from_pdf`, `chunk_text`), `vector_db` (`get_vector_store`, `save_vector_store`), `rag_chain` (`generate_rag_answer`).

#### Constants & Models
* `BASE_DIR = os.path.dirname(os.path.abspath(__file__))`
* `MAX_FILE_SIZE = 10 * 1024 * 1024` (10 MB)
* `ChatRequest(BaseModel)`: `question: str`, `filename: Optional[str] = None`.

#### Endpoints
* `GET /health` → [`health_check()`](file:///Users/sohail/Documents/GitHub/study-buddy/app.py#L44-L46): Returns `{"status": "ok", "message": "Study Buddy API is running"}`.
* `GET /api/documents/` → [`list_documents()`](file:///Users/sohail/Documents/GitHub/study-buddy/app.py#L48-L60): Loads vector store and returns deduplicated `[{"id", "name", "size"}, ...]`.
* `POST /api/documents/upload` → [`upload_document(file: UploadFile = File(...))`](file:///Users/sohail/Documents/GitHub/study-buddy/app.py#L62-L106): Validates PDF MIME type and `<= 10MB` size (using both `file.size` when available and `len(file_bytes)`), rejects empty/scanned PDFs with `400`, chunks text, embeds and saves atomically, and returns upload summary.
* `DELETE /api/documents/{filename}` → [`delete_document(filename: str)`](file:///Users/sohail/Documents/GitHub/study-buddy/app.py#L108-L126): Filters out chunks matching `filename` across `texts`, `embeddings`, and `metadatas`, then saves atomically.
* `POST /api/chat/` → [`chat_with_document(request: ChatRequest)`](file:///Users/sohail/Documents/GitHub/study-buddy/app.py#L128-L135): Calls `generate_rag_answer` and returns `{"answer": answer}` (or HTTP `500` with `detail`).
* `GET /` → [`serve_index()`](file:///Users/sohail/Documents/GitHub/study-buddy/app.py#L139-L141): Serves `index.html` via `FileResponse`.
* `GET /style.css` → [`serve_css()`](file:///Users/sohail/Documents/GitHub/study-buddy/app.py#L143-L145): Serves `style.css` via `FileResponse` with `media_type="text/css"`.

---

### 6.2 [`pdf_parser.py`](file:///Users/sohail/Documents/GitHub/study-buddy/pdf_parser.py)

#### Purpose
Provides in-memory PDF text extraction and overlapping text chunking.

#### Functions
* [`extract_text_from_pdf(file_bytes: bytes) -> str`](file:///Users/sohail/Documents/GitHub/study-buddy/pdf_parser.py#L8-L24): Wraps `file_bytes` in `BytesIO`, reads pages via `pypdf.PdfReader`, and concatenates non-empty `page.extract_text()` strings separated by `"\n"`.
* [`chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]`](file:///Users/sohail/Documents/GitHub/study-buddy/pdf_parser.py#L26-L42): Uses `RecursiveCharacterTextSplitter` with `separators=["\n\n", "\n", " ", ""]` to split text into overlapping chunks.

---

### 6.3 [`vector_db.py`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py)

#### Purpose
Implements embedding initialization, in-memory cosine similarity search, LangChain retriever adaptation, and thread-safe atomic pickle persistence.

#### Globals
* `PICKLE_DB_PATH`: Path to `vector_store.pkl` beside `vector_db.py`.
* `_store_lock`: `threading.Lock()` guarding disk reads and atomic writes.

#### Classes & Functions
* [`get_embedding_model()`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L16-L24): Returns `GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")`.
* [`SimpleVectorStore`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L26-L74):
  * `add_texts(texts, metadatas=None)`: Embeds `texts` and converts each vector with `list(map(float, emb))` (preventing protobuf `RepeatedScalarContainer` pickling errors) before extending `self.texts`, `self.embeddings`, and `self.metadatas`.
  * `similarity_search(query, k=3, filename=None)`: Embeds `query` as a `float` NumPy array, filters chunks by `filename` if provided, computes cosine similarity against matching embeddings, and returns top `k` `Document` instances.
* [`SimpleRetriever(BaseRetriever)`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L76-L84): Wraps `SimpleVectorStore.similarity_search` for LangChain (`k: int = 3` class default, overridden to `k=5` in `rag_chain.py`).
* [`get_vector_store()`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L86-L101): Acquires `_store_lock`, loads `vector_store.pkl` if present and valid, or logs and returns a new `SimpleVectorStore`.
* [`save_vector_store(store)`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L103-L127): Acquires `_store_lock`, normalizes embeddings to `list[float]`, writes to `vector_store.pkl.tmp`, flushes and calls `os.fsync()`, swaps via `os.replace()`, cleans up `.tmp` on failure, and re-raises exceptions so callers never silently report success on failed saves.

---

### 6.4 [`rag_chain.py`](file:///Users/sohail/Documents/GitHub/study-buddy/rag_chain.py)

#### Purpose
Selects the active LLM provider (`ChatGroq` or `ChatGoogleGenerativeAI` fallback), retrieves matching document chunks, and runs the `RetrievalQA` chain.

#### Functions
* [`get_llm()`](file:///Users/sohail/Documents/GitHub/study-buddy/rag_chain.py#L13-L25): Calls `load_dotenv(override=True)`.
  * If `GROQ_API_KEY` is set: reads `GROQ_MODEL` (default `"openai/gpt-oss-120b"`) and returns `ChatGroq(model_name=groq_model, temperature=0, groq_api_key=groq_key)`.
  * Otherwise: returns `ChatGoogleGenerativeAI(model="gemma-4-31b-it", temperature=0)`.
* [`generate_rag_answer(question: str, filename: str = None) -> str`](file:///Users/sohail/Documents/GitHub/study-buddy/rag_chain.py#L27-L65): Creates `SimpleRetriever(..., k=5, filename=filename)`, builds a `RetrievalQA` (`chain_type="stuff"`) chain with a concise educational prompt template, unwraps list-style reasoning outputs if returned, strips `<think>...</think>` blocks via `re.sub`, and returns the trimmed answer string.

---

### 6.5 [`index.html`](file:///Users/sohail/Documents/GitHub/study-buddy/index.html) & [`style.css`](file:///Users/sohail/Documents/GitHub/study-buddy/style.css)

#### Purpose
Single-page React 18 UI compiled in-browser via Babel Standalone, styled with custom CSS variables and automatic dark/light mode (`@media (prefers-color-scheme: dark)`).

#### Key Behaviors
* [`renderMarkdown(text)`](file:///Users/sohail/Documents/GitHub/study-buddy/index.html#L28-L38): Configures `marked` (`gfm: true, breaks: true`) and sanitizes HTML output via `DOMPurify.sanitize(...)`.
* **Components:** `Sidebar`, `UploadArea` (drag-and-drop + click upload with loading spinner), and `App` (per-document isolated `chatHistories`, API health badge, auto-scroll ref).
* **Error Visibility:** [`handleSendMessage`](file:///Users/sohail/Documents/GitHub/study-buddy/index.html#L311-L378) displays `error.response?.data?.detail` in the error message bubble if `/api/chat/` fails.
* **Markdown Styling:** [`style.css`](file:///Users/sohail/Documents/GitHub/study-buddy/style.css#L356-L427) styles `.message-content` paragraphs, headings, lists, bordered tables (`th`, `td`), inline code, and `pre` code blocks.

---

### 6.6 Configuration & Deployment Files
* [`requirements.txt`](file:///Users/sohail/Documents/GitHub/study-buddy/requirements.txt): Lists `fastapi`, `uvicorn`, `pypdf`, `python-multipart`, `langchain`, `langchain-community`, `langchain-core==0.1.53`, `langchain-google-genai`, `langchain-groq==0.1.5`, `python-dotenv`, `numpy`.
* [`.python-version`](file:///Users/sohail/Documents/GitHub/study-buddy/.python-version): Specifies `3.11.9`.
* [`render.yaml`](file:///Users/sohail/Documents/GitHub/study-buddy/render.yaml): Defines a free Render Python web service (`buildCommand: pip install -r requirements.txt`, `startCommand: uvicorn app:app --host 0.0.0.0 --port $PORT`, `healthCheckPath: /health`, `PYTHON_VERSION=3.11.9`, `GROQ_MODEL=openai/gpt-oss-120b`, plus prompt-on-deploy `GOOGLE_API_KEY` and `GROQ_API_KEY`).
* [`.env.example`](file:///Users/sohail/Documents/GitHub/study-buddy/.env.example): Documents `GOOGLE_API_KEY`, `GROQ_API_KEY`, and `GROQ_MODEL`.
* [`.gitignore`](file:///Users/sohail/Documents/GitHub/study-buddy/.gitignore): Prevents `.env`, `vector_store.pkl`, `venv/`, `__pycache__/`, and `.DS_Store` from being committed.

---

## 7. Data Pipeline & Mathematical Specifications

### 1. Text Chunking
Raw extracted PDF text $T$ is partitioned into overlapping segments $c_1, c_2, \dots, c_n$ using `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`).

### 2. Dense Vector Embeddings
Each chunk $c_i$ and query $Q$ is mapped into a $d$-dimensional dense vector space $\mathbb{R}^d$ using `models/gemini-embedding-001` (exact default $d$ determined by the Google Generative Language API):
$$\mathbf{e}_i = E(c_i) \in \mathbb{R}^d, \qquad \mathbf{q} = E(Q) \in \mathbb{R}^d$$

### 3. Document-Isolated Cosine Similarity
Let $I = \{i \mid \text{metadata}(c_i).\text{filename} == D_{\text{target}}\}$ (or all indices if `filename` is `None`). Similarity for each $i \in I$ is:
$$\text{Sim}(\mathbf{q}, \mathbf{e}_i) = \frac{\mathbf{q} \cdot \mathbf{e}_i}{\|\mathbf{q}\|_2 \|\mathbf{e}_i\|_2} = \frac{\sum_{j=1}^{d} q_j e_{i,j}}{\sqrt{\sum_{j=1}^{d} q_j^2} \sqrt{\sum_{j=1}^{d} e_{i,j}^2}}$$
If $\|\mathbf{q}\|_2 = 0$ or $\|\mathbf{e}_i\|_2 = 0$, similarity evaluates to `0.0`. The top $k=5$ indices sorted descending by `np.argsort(similarities)[::-1][:k]` are passed as context to the LLM.

---

## 8. Configuration and Environment Analysis

### Environment Variables
| Variable | Required | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `GOOGLE_API_KEY` | **Yes** | None | Required by `GoogleGenerativeAIEmbeddings` (`models/gemini-embedding-001`) and fallback `ChatGoogleGenerativeAI` |
| `GROQ_API_KEY` | Recommended | None | Enables primary Groq LLM inference; if omitted, falls back to `gemma-4-31b-it` |
| `GROQ_MODEL` | Optional | `openai/gpt-oss-120b` | Selects which Groq chat model ID `ChatGroq` invokes |

> **Security Note:** Actual credentials live only in `.env` locally (gitignored) or in the hosting provider's secret environment settings, and are never committed to source control.

---

## 9. Complete Execution Flow

```text
Server Startup (uvicorn app:app --reload  OR  uvicorn app:app --host 0.0.0.0 --port $PORT)
 ├── app.py: load_dotenv(), instantiate FastAPI, add CORSMiddleware
 ├── Register API routes (/health, /api/documents/*, /api/chat/)
 └── Register explicit UI routes (GET / -> index.html, GET /style.css -> style.css)
      │
      ├── [Browser Opens App]
      │    ├── GET / -> index.html (loads React, Babel, Axios, Marked, DOMPurify)
      │    ├── GET /style.css -> UI styles
      │    └── App mount effect:
      │         ├── GET /health -> updates API Active / Offline status badge
      │         └── GET /api/documents/ -> populates sidebar file list
      │
      ├── [User Uploads PDF]
      │    ├── POST /api/documents/upload
      │    ├── Validate MIME + <= 10MB size
      │    ├── pdf_parser.extract_text_from_pdf() -> validate non-empty text
      │    ├── pdf_parser.chunk_text() -> validate non-empty chunks
      │    ├── vector_db.get_vector_store() (under _store_lock)
      │    ├── store.add_texts() -> Google embeddings -> list[float]
      │    └── vector_db.save_vector_store() -> .tmp + fsync + os.replace()
      │
      └── [User Sends Question]
           ├── POST /api/chat/ ({"question", "filename"})
           ├── rag_chain.generate_rag_answer()
           │    ├── vector_db.get_vector_store()
           │    ├── SimpleRetriever(k=5, filename).invoke()
           │    ├── get_llm() -> ChatGroq(GROQ_MODEL) or ChatGoogleGenerativeAI
           │    └── RetrievalQA.invoke() -> strip <think> -> return answer
           └── React renders sanitized Markdown HTML inside .message-content
```

---

## 10. Dependency Map

```text
app.py
 ├── pdf_parser.py (extract_text_from_pdf, chunk_text)
 │    ├── pypdf (PdfReader)
 │    └── langchain.text_splitter (RecursiveCharacterTextSplitter)
 ├── vector_db.py (get_vector_store, save_vector_store)
 │    ├── langchain_google_genai (GoogleGenerativeAIEmbeddings)
 │    └── numpy, pickle, threading
 └── rag_chain.py (generate_rag_answer)
      ├── vector_db.py (get_vector_store, SimpleRetriever)
      ├── langchain_groq (ChatGroq)
      ├── langchain_google_genai (ChatGoogleGenerativeAI)
      └── langchain (RetrievalQA), langchain_core (PromptTemplate)
```

---

## 11. Error Handling and Edge Cases

| Scenario | Handling Strategy | Code Location |
| :--- | :--- | :--- |
| **Non-PDF Upload** | Raises `HTTPException(400, "Only PDF files are allowed.")` | [`app.py:L64-L65`](file:///Users/sohail/Documents/GitHub/study-buddy/app.py#L64-L65) |
| **File Size > 10MB (incl. `None` proxy size)** | Checks `file.size` if non-`None`, then checks `len(file_bytes) > MAX_FILE_SIZE` | [`app.py:L67-L73`](file:///Users/sohail/Documents/GitHub/study-buddy/app.py#L67-L73) |
| **Corrupted PDF** | Raises `HTTPException(500, "Failed to read PDF file.")` | [`app.py:L75-L78`](file:///Users/sohail/Documents/GitHub/study-buddy/app.py#L75-L78) |
| **Scanned / Empty PDF** | Raises `HTTPException(400, "No readable text found...")` before embedding | [`app.py:L80-L81`](file:///Users/sohail/Documents/GitHub/study-buddy/app.py#L80-L81) |
| **Protobuf Repeated Field Pickling** | Converts embeddings via `list(map(float, emb))` before storing/saving | [`vector_db.py:L41-L42`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L41-L42), [`vector_db.py:L109`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L109) |
| **Interrupted Disk Write** | Writes `.tmp` + `fsync` + `os.replace` under `_store_lock`; deletes `.tmp` and re-raises on error | [`vector_db.py:L103-L127`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L103-L127) |
| **Missing / Unreadable `vector_store.pkl`** | Logs error and returns a fresh empty `SimpleVectorStore` | [`vector_db.py:L86-L101`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L86-L101) |
| **Missing `GROQ_API_KEY`** | Falls back to `ChatGoogleGenerativeAI("gemma-4-31b-it")` | [`rag_chain.py:L23-L25`](file:///Users/sohail/Documents/GitHub/study-buddy/rag_chain.py#L23-L25) |
| **Division by Zero in Cosine Similarity** | Guards `norm_q > 0 and norm_e > 0`, returning `0.0` otherwise | [`vector_db.py:L62`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L62) |
| **Google Free-Tier Embed Rate Limit (429)** | **Unhandled batch throttling:** `embed_documents` sends all chunks at once; >100 chunks/min raises `500` | [`vector_db.py:L41`](file:///Users/sohail/Documents/GitHub/study-buddy/vector_db.py#L41), [`app.py:L99-L101`](file:///Users/sohail/Documents/GitHub/study-buddy/app.py#L99-L101) |

---

## 12. Security, Testing & Code Quality Review

### Security Controls
* **Explicit Static File Routing:** Only `/` (`index.html`) and `/style.css` (`style.css`) are served, preventing public download of `.py` source files, `vector_store.pkl`, or `.env`.
* **XSS Protection:** Markdown HTML rendered in `index.html` is sanitized with `DOMPurify.sanitize(...)` before injection via `dangerouslySetInnerHTML`.
* **Git Exclusion:** `.env` and `vector_store.pkl` are excluded in `.gitignore`.
* **Public Demo Considerations:** Currently there is no authentication, per-user session isolation, or API rate limiting; on ephemeral free tiers (such as Render Free), `vector_store.pkl` resets whenever the container restarts or sleeps.

### Testing Status
* No formal `pytest` / unit test suite directory exists in the repository (ad-hoc verification scripts and `TestClient` checks were run manually during development).

### Optimization Opportunities
1. **Batching & Backoff for >100-Chunk PDFs:** Google AI Studio's free embedding tier caps requests at 100 chunks/minute. Batching `embed_documents` with retry/backoff on `429` (and returning `429` instead of `500` in `app.py`) would allow uploading large textbooks reliably.
2. **Threadpool Execution for Sync Calls:** Running `extract_text_from_pdf`, `embed_documents`, and `qa_chain.invoke` via `fastapi.concurrency.run_in_threadpool` (or sync route handlers) avoids blocking FastAPI's async event loop under concurrent requests.
3. **Persistent Vector Storage:** Replacing local pickle persistence with a hosted/persistent vector database (or Render persistent disk) prevents uploaded PDFs from resetting across container restarts.

---

## 13. Technical Glossary

* **RAG (Retrieval-Augmented Generation):** Combining semantic vector retrieval with an LLM so answers are grounded in retrieved document excerpts.
* **Embedding Vector:** A dense floating-point array representing the semantic meaning of a text chunk or query.
* **Cosine Similarity:** Normalized dot product measuring directional similarity between two vectors.
* **Atomic File Replace (`os.replace`):** Writing to a temporary file first and atomically swapping it into place so readers never observe half-written files.
* **GFM (GitHub-Flavored Markdown):** Markdown extension supporting tables, task lists, and fenced code blocks.
* **Groq LPU:** Language Processing Unit hardware designed for low-latency LLM token generation.
