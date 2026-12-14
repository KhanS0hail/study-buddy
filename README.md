# 📚 Study Buddy - RAG AI Learning Platform

Study Buddy is a lightweight, high-performance Retrieval-Augmented Generation (RAG) platform that allows users to upload PDF documents and ask questions in real-time.

Powered by **Groq (`openai/gpt-oss-120b`)**, **Google Gemini Embeddings**, and **FastAPI**.

---

## ⚡ Features

- 📄 **PDF Upload & Chunking:** Processes PDF files using `PyPDF` and `RecursiveCharacterTextSplitter`.
- 🔍 **Document-Isolated RAG:** Select any uploaded document in the sidebar to restrict vector search context to that file.
- ⚡ **Groq Inference:** Instant responses powered by Groq's high-speed LPU infrastructure.
- 🎨 **Modern React UI:** Dark-mode glassmorphic single-page UI built with React 18 & Vanilla CSS.
- 🚀 **Unified FastAPI Server:** Serves both REST endpoints and frontend static files on a single port.

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/study-buddy.git
cd study-buddy
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Add API Keys
Create a `.env` file in the root directory:
```env
GOOGLE_API_KEY=your_google_gemini_api_key
GROQ_API_KEY=your_groq_api_key
```

### 4. Run the Application
```bash
uvicorn app:app --reload
```

Open **http://localhost:8000** in your browser!
