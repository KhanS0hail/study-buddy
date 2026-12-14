from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv
import logging
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from pdf_parser import extract_text_from_pdf, chunk_text
from vector_db import get_vector_store, save_vector_store
from rag_chain import generate_rag_answer

# Load environment variables
load_dotenv()

logger = logging.getLogger("uvicorn")

app = FastAPI(
    title="Study Buddy API",
    description="Unified backend and static frontend server for Study Buddy RAG",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

class ChatRequest(BaseModel):
    question: str
    filename: Optional[str] = None

# --- API ROUTES ---

@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Study Buddy API is running"}

@app.get("/api/documents/")
async def list_documents():
    try:
        vector_store = get_vector_store()
        unique_docs = {}
        for meta in vector_store.metadatas:
            if meta and "filename" in meta:
                name = meta["filename"]
                size = meta.get("size", "Unknown Size")
                unique_docs[name] = {"id": name, "name": name, "size": size}
        return list(unique_docs.values())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to retrieve documents: {str(e)}")

@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")
        
    if file.size is not None and file.size > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File is too large. Maximum size is 10MB.")

    file_bytes = await file.read()
    file_size = len(file_bytes)
    if file_size > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File is too large. Maximum size is 10MB.")
    
    try:
        extracted_text = extract_text_from_pdf(file_bytes)
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to read PDF file.")

    if not extracted_text or not extracted_text.strip():
        raise HTTPException(status_code=400, detail="No readable text found in this PDF (it may be scanned or image-only).")

    try:
        chunks = chunk_text(extracted_text)
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to process text chunks.")

    if not chunks:
        raise HTTPException(status_code=400, detail="Could not extract text chunks from this PDF.")

    try:
        vector_store = get_vector_store()
        size_in_mb = file_size / (1024 * 1024)
        size_str = f"{size_in_mb:.2f} MB" if size_in_mb > 0.1 else f"{file_size / 1024:.0f} KB"
        
        metadatas = [{"filename": file.filename, "size": size_str} for _ in chunks]
        vector_store.add_texts(texts=chunks, metadatas=metadatas)
        save_vector_store(vector_store)
    except Exception as e:
        logger.error(f"Failed to save document to vector store: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to save document.")

    return {
        "filename": file.filename,
        "size": size_str,
        "num_chunks": len(chunks),
        "message": "Document uploaded and embedded successfully!"
    }

@app.delete("/api/documents/{filename}")
async def delete_document(filename: str):
    try:
        vector_store = get_vector_store()
        indices_to_keep = [
            i for i, meta in enumerate(vector_store.metadatas)
            if not (meta and meta.get("filename") == filename)
        ]
        
        vector_store.texts = [vector_store.texts[i] for i in indices_to_keep]
        vector_store.embeddings = [vector_store.embeddings[i] for i in indices_to_keep]
        vector_store.metadatas = [vector_store.metadatas[i] for i in indices_to_keep]
        
        save_vector_store(vector_store)
        return {"message": f"Document '{filename}' deleted successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")

@app.post("/api/chat/")
async def chat_with_document(request: ChatRequest):
    try:
        answer = generate_rag_answer(question=request.question, filename=request.filename)
        return {"answer": answer}
    except Exception as e:
        logger.error(f"Chat failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {str(e)}")

# --- STATIC FILES (Frontend UI) ---
# Serve only index.html and style.css explicitly so backend source/data files stay private
@app.get("/", include_in_schema=False)
def serve_index():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))

@app.get("/style.css", include_in_schema=False)
def serve_css():
    return FileResponse(os.path.join(BASE_DIR, "style.css"), media_type="text/css")
