# Complete Technical Architecture and Implementation Documentation: Study Buddy RAG Platform

---

## 1. Executive Summary

**Study Buddy** is an asynchronous, document-isolated Retrieval-Augmented Generation (RAG) platform. It allows users to upload PDF documents, extract and chunk document text, generate dense vector embeddings, persist vectors locally, and query documents using state-of-the-art Large Language Models (LLMs)—specifically **Groq LLaMA 3.3 70B** with **Google Gemini Gemma-4 31B** as a fallback option.

The repository is built as a single-unit, unified web application where a high-performance **FastAPI** backend serves both the RESTful API endpoints and the single-page React frontend interface.

### Core Architectural Highlights
* **Zero-Build Single-Page Application (SPA):** The frontend relies on React 18, Babel Standalone, and Axios loaded dynamically via CDN, eliminating Node.js/Vite compilation overhead.
* **Unified Single-Port Deployment:** FastAPI handles API routing and mounts static asset serving on port `8000`, eliminating Cross-Origin Resource Sharing (CORS) complexity during local runtime.
* **Document-Isolated Vector Store:** A custom, lightweight, in-memory vector store built on `numpy` cosine similarity that isolates retrieval context per document file.
* **High-Speed LPU/GPU Inference Pipeline:** Leverages `ChatGroq` (LLaMA 3.3 70B) for sub-second text generation and `GoogleGenerativeAIEmbeddings` (`gemini-embedding-001`) for semantic feature extraction.

---

## 2. Project Overview

### Purpose & Objectives
The platform assists students and researchers in analyzing lengthy, complex technical PDFs (textbooks, research papers, documentation). It enables interactive Q&A grounded strictly in the retrieved text of selected documents, preventing LLM hallucinations.

### Domain & Problem Statement
Standard LLMs suffer from strict context window constraints and hallucination when asked about specific user documents. RAG solves this by converting raw text into semantic vector embeddings, performing similarity search against user queries, and providing relevant document passages as context to the LLM.

### Input & Output Specifications
* **Primary Inputs:**
  * PDF documents (`.pdf`, maximum file size: 10 MB).
  * Text-based user queries (JSON string payloads).
  * Configuration environment variables (`GOOGLE_API_KEY`, `GROQ_API_KEY`).
* **Primary Outputs:**
  * Extracted text metadata (chunk counts, document name, formatted file sizes).
  * RAG-generated concise, educational answers (JSON string responses).
  * Persisted binary vector store (`vector_store.pkl`).

---

## 3. Technology Stack

| Layer | Technology | Purpose / Role |
| :--- | :--- | :--- |
| **Language** | Python 3.11+ | Backend execution, RAG chain orchestration, data processing |
| **Language** | JavaScript (ES6+ / JSX) | Browser UI component rendering (compiled in-browser via Babel) |
| **Language** | HTML5 / CSS3 | DOM structure, custom CSS variables, dark-mode styling |
| **Web Framework** | FastAPI `v0.140.0` | Asynchronous REST API routing & static file serving |
| **ASGI Server** | Uvicorn `v0.51.0` | High-performance asynchronous HTTP server interface |
| **PDF Extraction** | PyPDF `v6.14.2` | Byte-level PDF parsing and page-by-page text extraction |
| **RAG Orchestration** | LangChain `v0.1.20` | Prompt templating, document retrieval, chain orchestration |
| **LLM Provider (Primary)**| Groq (`ChatGroq`) | LLaMA 3.3 70B inference via Groq LPU engine |
| **LLM Provider (Fallback)**| Google AI Studio (`ChatGoogleGenerativeAI`) | Gemma 4 31B IT fallback model |
| **Embedding Engine** | Google Generative AI (`gemini-embedding-001`) | 768-dimensional dense text vector embedding generation |
| **Vector Processing** | NumPy `v1.26.4` | Vector math (dot product, Euclidean norm, cosine similarity) |
| **Data Persistence** | Pickle (Python Standard Library) | Binary serialization of vector embeddings and document metadata |
| **Frontend Core** | React 18 & ReactDOM 18 (CDN) | Declarative UI state management and virtual DOM rendering |
| **Compiler & HTTP Client**| Babel Standalone & Axios (CDN) | On-the-fly JSX compilation & REST API requests |

---

## 4. End-to-End System Architecture

```text
[ User Interface (index.html + React 18) ]
                    │
                    ├── 1. Upload PDF (POST /api/documents/upload)
                    ├── 2. Query Document (POST /api/chat/)
                    └── 3. Manage Files (GET / DELETE /api/documents/)
                    │
                    ▼
[ FastAPI Server (app.py) ]
                    │
       ┌────────────┴───────────────────────────┐
       ▼                                        ▼
[ PDF Ingestion Pipeline ]             [ RAG Retrieval Pipeline ]
       │                                        │
       ├─ BytesIO / PyPDF Parsing               ├─ Document-Isolated Vector Search
       ├─ RecursiveTextSplitter (1000/200)      │   (SimpleVectorStore in vector_db.py)
       ├─ Gemini Embeddings (768-d vectors)     │        │
       └─ Save to Pickle (vector_store.pkl)      │        ├─ Gemini Query Embedding
                                                │        └─ NumPy Cosine Similarity Filtering
                                                │
                                                ▼
                                       [ LLM Orchestration Engine ]
                                       (rag_chain.py / RetrievalQA)
                                                │
                                                ├── Groq API (LLaMA 3.3 70B) [Primary]
                                                └── Gemini API (Gemma 4 31B) [Fallback]
                                                │
                                                ▼
                                       [ Answer Response Payload ]
```

### Detailed Execution Pipelines

#### Document Ingestion Pipeline
1. Client sends PDF binary stream via `POST /api/documents/upload`.
2. FastAPI validates content type (`application/pdf`) and file size (`<= 10MB`).
3. `pdf_parser.extract_text_from_pdf` wraps bytes in `io.BytesIO` and uses `pypdf.PdfReader` to extract plain text page by page.
4. `pdf_parser.chunk_text` applies `RecursiveCharacterTextSplitter` (chunk size: 1000 characters, overlap: 200 characters).
5. `vector_db.get_vector_store` calls `GoogleGenerativeAIEmbeddings` (`models/gemini-embedding-001`) to generate vector representations for each text chunk.
6. Chunks, embeddings, and metadata (`filename`, `size`) are appended to `SimpleVectorStore` and serialized to disk via `pickle.dump` at `vector_store.pkl`.

#### Query & Retrieval Pipeline
1. Client sends query payload `{"question": "...", "filename": "doc.pdf"}` via `POST /api/chat/`.
2. `rag_chain.generate_rag_answer` instantiates `SimpleRetriever` configured with `k=3` and `filename="doc.pdf"`.
3. `SimpleVectorStore.similarity_search` embeds the query string into a vector.
4. Cosine similarity is computed against all stored embeddings whose metadata matches `filename`.
5. Top $k=3$ relevant document chunks are packed into a `langchain.core.documents.Document` list.
6. Prompt Template injects the context and user query into the `RetrievalQA` ("stuff" type) chain.
7. `ChatGroq` (or `ChatGoogleGenerativeAI`) generates the final educational response.

---

## 5. Complete Directory and File Structure

```text
study-buddy/
├── .env                  # Environment secrets (GROQ_API_KEY, GOOGLE_API_KEY)
├── .env.example          # Environment variable template for repository setup
├── .gitignore            # Git exclusion rules (venv, .env, vector_store.pkl, cache)
├── README.md             # Project quickstart and feature overview
├── app.py                # FastAPI entry point & unified API / static file server
├── index.html            # React 18 single-page application frontend UI
├── pdf_parser.py         # Utility module for PDF parsing & character text splitting
├── rag_chain.py          # RAG orchestration module & LLM provider selection
├── requirements.txt      # Python package dependencies & version pins
├── style.css             # Comprehensive UI CSS styling, CSS variables & animations
├── vector_db.py          # Custom vector store, retriever adapter & pickle storage logic
└── vector_store.pkl      # Binary serialized database file storing text & vectors
```

---

## 6. File-by-File Technical Analysis

### 6.1 `app.py`

#### Purpose
`app.py` is the central application entry point. It instantiates the FastAPI application, configures CORS middleware, defines all RESTful HTTP endpoints (`/health`, `/api/documents/`, `/api/chat/`), handles file uploads/deletions, and mounts static file serving to host `index.html` and `style.css` on the same port.

#### Imports
* **Standard Library:** `logging`, `os`, `typing.Optional`.
* **Third-Party:** 
  * `fastapi.FastAPI`, `File`, `UploadFile`, `HTTPException`
  * `fastapi.middleware.cors.CORSMiddleware`
  * `fastapi.staticfiles.StaticFiles`
  * `pydantic.BaseModel`
  * `dotenv.load_dotenv`
* **Project-Local:**
  * `pdf_parser.extract_text_from_pdf`, `chunk_text`
  * `vector_db.get_vector_store`, `save_vector_store`
  * `rag_chain.generate_rag_answer`

#### Classes
* `ChatRequest(BaseModel)`: Pydantic request model for chat endpoint.
  * Attributes: `question: str`, `filename: Optional[str] = None`.

#### Global Variables & Constants
* `logger`: Logger instance attached to `"uvicorn"`.
* `app`: FastAPI application instance.
* `MAX_FILE_SIZE`: Integer constant equal to `10485760` bytes (10 MB).

#### Functions / Endpoint Handlers

##### `health_check()`
* **Decorator:** `@app.get("/health")`
* **Returns:** `dict` (`{"status": "ok", "message": "..."}`)
* **Logic:** Returns server operational status for health check monitoring.

##### `list_documents()`
* **Decorator:** `@app.get("/api/documents/")`
* **Returns:** `list[dict]` containing unique document metadata (`id`, `name`, `size`).
* **Logic:** Obtains vector store via `get_vector_store()`, iterates over `vector_store.metadatas`, deduplicates documents by filename, and returns unique document records.

##### `upload_document(file: UploadFile = File(...))`
* **Decorator:** `@app.post("/api/documents/upload")`
* **Parameters:** `file: UploadFile`
* **Returns:** `dict` with upload status, filename, formatted size string, and chunk count.
* **Logic:** 
  1. Validates `file.content_type == "application/pdf"`.
  2. Validates `file.size <= MAX_FILE_SIZE`.
  3. Reads raw file bytes using `await file.read()`.
  4. Calls `extract_text_from_pdf(file_bytes)`.
  5. Chunks text using `chunk_text(extracted_text)`.
  6. Formats file size string (MB or KB).
  7. Attaches metadata to chunks: `[{"filename": file.filename, "size": size_str}, ...]`.
  8. Adds texts and metadata to vector store, then calls `save_vector_store()`.

##### `delete_document(filename: str)`
* **Decorator:** `@app.delete("/api/documents/{filename}")`
* **Parameters:** `filename: str`
* **Returns:** `dict` confirmation message.
* **Logic:** Obtains vector store, identifies indices where `meta.get("filename") != filename`, filters `texts`, `embeddings`, and `metadatas` arrays in place, and calls `save_vector_store()`.

##### `chat_with_document(request: ChatRequest)`
* **Decorator:** `@app.post("/api/chat/")`
* **Parameters:** `request: ChatRequest`
* **Returns:** `dict` (`{"answer": str}`)
* **Logic:** Invokes `generate_rag_answer(question=request.question, filename=request.filename)` and returns the resulting answer string.

##### Static File Mount
* `app.mount("/", StaticFiles(directory=".", html=True), name="static")`
* Serves the root directory static assets (`index.html`, `style.css`).

---

### 6.2 `pdf_parser.py`

#### Purpose
Provides PDF text extraction and recursive character text splitting utilities.

#### Imports
* **Standard Library:** `io.BytesIO`, `logging`.
* **Third-Party:**
  * `pypdf.PdfReader`
  * `langchain.text_splitter.RecursiveCharacterTextSplitter`

#### Functions

##### `extract_text_from_pdf(file_bytes: bytes) -> str`
* **Parameters:** `file_bytes: bytes`
* **Returns:** `str` (Full concatenated plain text)
* **Logic:** Wraps raw bytes in `BytesIO`, instantiates `PdfReader`, iterates over `reader.pages`, calls `page.extract_text()`, and concatenates page text with newlines.

##### `chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]`
* **Parameters:** `text: str`, `chunk_size: int` (default 1000), `chunk_overlap: int` (default 200)
* **Returns:** `list[str]`
* **Logic:** Instantiates `RecursiveCharacterTextSplitter` with separators `["\n\n", "\n", " ", ""]`, splits input text into overlapping chunks, logs chunk count, and returns the chunk list.

---

### 6.3 `vector_db.py`

#### Purpose
Implements the in-memory vector database (`SimpleVectorStore`), custom LangChain retriever adapter (`SimpleRetriever`), embedding model loader, and binary disk persistence using `pickle`.

#### Imports
* **Standard Library:** `typing.List`, `typing.Any`, `pickle`, `os`, `logging`.
* **Third-Party:**
  * `numpy` (as `np`)
  * `langchain_google_genai.GoogleGenerativeAIEmbeddings`
  * `langchain_core.retrievers.BaseRetriever`
  * `langchain_core.documents.Document`
  * `langchain_core.callbacks.CallbackManagerForRetrieverRun`

#### Constants
* `PICKLE_DB_PATH`: `os.path.join(os.path.dirname(__file__), "vector_store.pkl")`

#### Classes

##### `SimpleVectorStore`
Custom lightweight in-memory vector database.
* **Constructor (`__init__`):**
  * `self.embedding_model = embedding_model`
  * `self.texts = []` (List of strings)
  * `self.embeddings = []` (List of 768-dimensional float lists)
  * `self.metadatas = []` (List of metadata dicts)
* **Methods:**
  * `add_texts(texts: List[str], metadatas: List[dict] = None)`:
    Generates embeddings via `self.embedding_model.embed_documents(texts)`, appends texts, embeddings, and metadatas to internal lists.
  * `similarity_search(query: str, k: int = 3, filename: str = None) -> List[Document]`:
    Generates query embedding via `self.embedding_model.embed_query(query)`. Iterates over `self.embeddings`. If `filename` is specified, skips chunks where metadata filename does not match. Computes Cosine Similarity:
    $$\text{Cosine Similarity} = \frac{\mathbf{q} \cdot \mathbf{e}}{\|\mathbf{q}\|_2 \|\mathbf{e}\|_2}$$
    Sorts similarity scores descending using `np.argsort(similarities)[::-1][:k]` and returns the top $k$ corresponding `Document` objects.

##### `SimpleRetriever(BaseRetriever)`
Adapter class enabling LangChain QA chains to query `SimpleVectorStore`.
* **Fields:** `vector_store: Any`, `k: int = 3`, `filename: str = None`.
* **Methods:**
  * `_get_relevant_documents(query: str, *, run_manager: CallbackManagerForRetrieverRun = None) -> List[Document]`:
    Calls `self.vector_store.similarity_search(query, k=self.k, filename=self.filename)`.

#### Functions

##### `get_embedding_model()`
* **Returns:** `GoogleGenerativeAIEmbeddings` configured with `model="models/gemini-embedding-001"`.

##### `get_vector_store() -> SimpleVectorStore`
* **Returns:** `SimpleVectorStore` instance.
* **Logic:** Checks if `PICKLE_DB_PATH` exists. If found, opens in binary read mode (`rb`), loads dict (`texts`, `embeddings`, `metadatas`), populates a new `SimpleVectorStore` instance, and returns it. If not found or corrupted, returns a fresh empty store.

##### `save_vector_store(store: SimpleVectorStore)`
* **Parameters:** `store: SimpleVectorStore`
* **Logic:** Serializes dict `{"texts": store.texts, "embeddings": store.embeddings, "metadatas": store.metadatas}` to `vector_store.pkl` using `pickle.dump`.

---

### 6.4 `rag_chain.py`

#### Purpose
Orchestrates LLM provider selection (Groq vs. Gemini fallback) and constructs the LangChain `RetrievalQA` chain to perform document Q&A.

#### Imports
* **Standard Library:** `os`, `logging`.
* **Third-Party:**
  * `dotenv.load_dotenv`
  * `langchain_groq.ChatGroq`
  * `langchain_google_genai.ChatGoogleGenerativeAI`
  * `langchain_core.prompts.PromptTemplate`
  * `langchain.chains.RetrievalQA`
* **Project-Local:**
  * `vector_db.get_vector_store`, `SimpleRetriever`

#### Functions

##### `get_llm()`
* **Returns:** `BaseChatModel` (`ChatGroq` or `ChatGoogleGenerativeAI`)
* **Logic:** Calls `load_dotenv(override=True)`. Reads `GROQ_API_KEY` from environment variables:
  * If present: Returns `ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0, groq_api_key=groq_key)`.
  * If absent: Returns `ChatGoogleGenerativeAI(model="gemma-4-31b-it", temperature=0)`.

##### `generate_rag_answer(question: str, filename: str = None) -> str`
* **Parameters:** `question: str`, `filename: str = None`
* **Returns:** `str` (Final formatted answer)
* **Logic:**
  1. Retrieves vector store via `get_vector_store()`.
  2. Constructs `SimpleRetriever` with `k=3` and `filename`.
  3. Obtains LLM instance via `get_llm()`.
  4. Defines prompt template containing strict educational context instructions.
  5. Builds `RetrievalQA.from_chain_type` ("stuff" type).
  6. Invokes chain with `{"query": question}`.
  7. Parses response result string (handling list output formats if returned by reasoning models).

---

### 6.5 `index.html`

#### Purpose
Single-page React user interface written in JSX and compiled in-browser by Babel Standalone.

#### Component Breakdown

##### 1. `Sidebar({ documents, selectedDocId, onSelectDoc, onDeleteDoc, children })`
Renders left-side navigation bar displaying uploaded study materials, active document highlight states, document deletion triggers, and embeds the `UploadArea` child component.

##### 2. `UploadArea({ onFileUpload })`
Renders drag-and-drop file upload zone. Handles drag events (`onDragOver`, `onDragLeave`, `onDrop`), file type validation (`application/pdf`), `FormData` serialization, and `POST` requests to `/api/documents/upload` using Axios.

##### 3. `App()`
Root container managing overall application state:
* `backendStatus`: Connection status badge (`'connected'` vs `'disconnected'`) fetched from `/health`.
* `documents`: List of uploaded document metadata array.
* `selectedDocId`: ID/filename of currently active document.
* `chatHistories`: Object mapping document IDs to isolated message arrays.
* `inputText`: Chat input bar binding.
* `messagesEndRef`: Auto-scroll DOM anchor ref.

---

### 6.6 `style.css`

#### Purpose
Defines styling rules, design tokens, color schemes, responsive grid layouts, status animations, glassmorphism cards, scrollbar formatting, and dark-mode color overlays via `:root` and `@media (prefers-color-scheme: dark)`.

#### Key Design Variables
* Light Mode Background: `#f8fafc`
* Dark Mode Background: `#020617`
* Primary Accent: `hsl(262, 80%, 50%)` (Indigo / Purple)
* Sidebar Background: `#0f172a` (Deep Slate)
* Animations: `pulse` (API active indicator), `messageSlideIn` (chat bubbles), `spin` (uploading spinner).

---

## 7. Data Pipeline & Mathematical Specifications

### Vector Embeddings & Similarity Search Mathematics

#### 1. Text Chunking
Long text $T$ is split into chunks $c_1, c_2, \dots, c_n$ where each chunk size $|c_i| \le 1000$ characters, with overlap $|c_i \cap c_{i+1}| = 200$ characters.

#### 2. Vector Embedding Mapping
Each chunk $c_i$ is mapped to a 768-dimensional real vector space $\mathbb{R}^{768}$ using `models/gemini-embedding-001`:
$$E(c_i) = \mathbf{e}_i \in \mathbb{R}^{768}$$

#### 3. Cosine Similarity Formula
Given a query $Q$ mapped to vector $\mathbf{q} \in \mathbb{R}^{768}$, cosine similarity against chunk vector $\mathbf{e}_i$ is computed as:

$$\text{Sim}(\mathbf{q}, \mathbf{e}_i) = \frac{\mathbf{q} \cdot \mathbf{e}_i}{\|\mathbf{q}\|_2 \|\mathbf{e}_i\|_2} = \frac{\sum_{j=1}^{768} q_j e_{i,j}}{\sqrt{\sum_{j=1}^{768} q_j^2} \sqrt{\sum_{j=1}^{768} e_{i,j}^2}}$$

#### 4. Top-$k$ Selection with Document Filtering
Let $D_{\text{target}}$ be the target document filename. The filtered index set $I$ is:
$$I = \{i \mid \text{metadata}(c_i).\text{filename} == D_{\text{target}}\}$$
The top $k=3$ retrieved documents correspond to indices:
$$\arg\max_{i \in I}^{k=3} \text{Sim}(\mathbf{q}, \mathbf{e}_i)$$

---

## 8. Configuration and Environment Analysis

### Environment Variables (`.env`)

```env
GOOGLE_API_KEY=AQ.Ab8...           # Google AI Studio key for Gemini Embeddings & Fallback LLM
GROQ_API_KEY=gsk_4l...             # Groq API key for LLaMA 3.3 70B high-speed inference
```

> **Security Note:** Secrets are loaded dynamically via `python-dotenv` (`load_dotenv(override=True)`). `.env` is explicitly listed in `.gitignore` to prevent credential exposure.

### Dependency Management (`requirements.txt`)

```text
fastapi                      # Web framework
uvicorn                      # ASGI server
pypdf                        # PDF parsing
langchain                    # RAG framework
langchain-community          # Community integrations
langchain-core==0.1.53       # Core abstractions
langchain-google-genai       # Google Gemini integration
langchain-groq==0.1.5        # Groq LLaMA integration
python-dotenv                # Environment management
numpy                        # Math & vector operations
```

---

## 9. Complete Execution Flow

```text
Uvicorn Server Startup (uvicorn app:app --reload)
 ├── load_dotenv()
 ├── Initialize FastAPI App Instance
 ├── Mount CORSMiddleware
 └── Mount StaticFiles (directory=".", html=True) at "/"
      │
      ├── [User Accesses http://localhost:8000/]
      │    ├── Browser requests GET / -> serves index.html
      │    ├── index.html loads React 18, Babel, Axios, style.css
      │    └── React App Component Mounts:
      │         ├── GET /health -> Check API status (updates status dot)
      │         └── GET /api/documents/ -> Fetches existing uploaded PDF list
      │
      ├── [User Uploads PDF]
      │    ├── POST /api/documents/upload (FormData containing file)
      │    ├── app.upload_document()
      │    │    ├── pdf_parser.extract_text_from_pdf() -> pypdf extraction
      │    │    ├── pdf_parser.chunk_text() -> RecursiveCharacterTextSplitter
      │    │    ├── vector_db.get_vector_store() -> loads SimpleVectorStore
      │    │    ├── store.add_texts() -> GoogleGenerativeAIEmbeddings
      │    │    └── vector_db.save_vector_store() -> dumps to vector_store.pkl
      │    └── Returns JSON response -> React updates document list state
      │
      └── [User Asks Question]
           ├── POST /api/chat/ (payload: {"question": "...", "filename": "doc.pdf"})
           ├── app.chat_with_document()
           │    └── rag_chain.generate_rag_answer()
           │         ├── vector_db.get_vector_store()
           │         ├── vector_db.SimpleRetriever.similarity_search()
           │         │    └── Cosine similarity matching (filtered by filename)
           │         ├── rag_chain.get_llm() -> ChatGroq or ChatGoogleGenerativeAI
           │         ├── RetrievalQA.invoke() -> Executes prompt & context
           │         └── Returns text answer
           └── React updates chat UI bubble with response
```

---

## 10. Dependency Map

```text
app.py
 ├── pdf_parser.py (extract_text_from_pdf, chunk_text)
 ├── vector_db.py (get_vector_store, save_vector_store)
 └── rag_chain.py (generate_rag_answer)
      └── vector_db.py (get_vector_store, SimpleRetriever)
           └── langchain_google_genai (GoogleGenerativeAIEmbeddings)
```

---

## 11. Error Handling and Edge Cases

| Scenario | Handling Strategy | Code Location |
| :--- | :--- | :--- |
| **Non-PDF Upload** | Throws `HTTPException(400, "Only PDF files are allowed.")` | `app.py:L62` |
| **File Size > 10MB** | Throws `HTTPException(400, "File is too large...")` | `app.py:L65` |
| **Corrupted PDF** | Catches exception, throws `HTTPException(500, "Failed to read PDF file.")` | `app.py:L72` |
| **Missing Vector File** | `get_vector_store()` catches missing file and initializes new store | `vector_db.py:L96` |
| **Missing Groq Key** | `get_llm()` falls back gracefully to `ChatGoogleGenerativeAI` | `rag_chain.py:L21` |
| **Empty Vector Store** | `similarity_search()` returns empty list `[]` without throwing error | `vector_db.py:L49` |
| **Division by Zero in Cosine Sim**| Check `norm_q > 0 and norm_e > 0` before division | `vector_db.py:L60` |

---

## 12. Code Quality and Engineering Review

### Strengths
1. **Zero-Build Frontend Architecture:** Eliminates complex JavaScript toolchains (webpack/vite/npm), making local startup instantaneous via Python Uvicorn.
2. **Document Isolation:** Excellent implementation of filename-based metadata filtering during similarity search, preventing cross-document prompt contamination.
3. **Graceful Degradation:** Automatic LLM provider fallback (`Groq LLaMA 3` $\rightarrow$ `Google Gemini`) guarantees high system availability.
4. **Lightweight Vector Store:** Pure Python/NumPy implementation avoids heavy C++ compiled native vector DB dependencies (Chroma/FAISS).

### Optimization & Refactoring Opportunities
1. **Asynchronous I/O for CPU-bound tasks:** PDF text extraction (`pypdf`) and embedding API calls in `app.py` run synchronously inside async endpoint handlers. Using FastAPI background tasks or `fastapi.concurrency.run_in_threadpool` would prevent blocking the ASGI event loop during large file uploads.
2. **In-Memory Scale Limits:** `SimpleVectorStore` stores all embeddings in a Python list. For datasets exceeding ~50,000 chunks, transitioning to FAISS or Chroma vector indexes will maintain sub-10ms search speeds.

---

## 13. Technical Glossary

* **RAG (Retrieval-Augmented Generation):** Technique combining vector retrieval with LLMs to ground AI responses in specific document passages.
* **Embedding Vector:** A dense numerical vector representation (e.g., 768 float values) representing semantic text meaning.
* **Cosine Similarity:** Normalized dot product metric measuring directional alignment between two vectors in multi-dimensional space.
* **LangChain:** Framework for chaining LLMs, prompt templates, and retrievers into execution pipelines.
* **Groq LPU:** Language Processing Unit hardware optimized specifically for ultra-low latency LLM inference.
* **ASGI (Asynchronous Server Gateway Interface):** Standard interface between async Python web servers (Uvicorn) and applications (FastAPI).
