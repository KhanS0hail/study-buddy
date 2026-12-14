from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from typing import List, Any
import numpy as np
import pickle
import os
import logging
import threading

logger = logging.getLogger("uvicorn")

PICKLE_DB_PATH = os.path.join(os.path.dirname(__file__), "vector_store.pkl")
_store_lock = threading.Lock()

def get_embedding_model():
    """
    Initializes Google Generative AI embeddings model (gemini-embedding-001).
    """
    try:
        return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    except Exception as e:
        logger.error(f"Failed to load embedding model: {str(e)}")
        raise e

class SimpleVectorStore:
    """
    In-memory vector database using numpy for cosine similarity.
    Saved to disk via pickle.
    """
    def __init__(self, embedding_model):
        self.embedding_model = embedding_model
        self.texts = []
        self.embeddings = []
        self.metadatas = []

    def add_texts(self, texts: List[str], metadatas: List[dict] = None):
        if not texts:
            return
        raw_embeddings = self.embedding_model.embed_documents(texts)
        new_embeddings = [list(map(float, emb)) for emb in raw_embeddings]
        self.texts.extend(texts)
        self.embeddings.extend(new_embeddings)
        if metadatas:
            self.metadatas.extend(metadatas)
        else:
            self.metadatas.extend([{} for _ in texts])

    def similarity_search(self, query: str, k: int = 3, filename: str = None) -> List[Document]:
        if not self.embeddings:
            return []
        query_vector = np.asarray(list(map(float, self.embedding_model.embed_query(query))), dtype=float)
        
        similarities = []
        indices = []
        for i, emb in enumerate(self.embeddings):
            if filename and (not self.metadatas[i] or self.metadatas[i].get("filename") != filename):
                continue
            dot_val = np.dot(query_vector, emb)
            norm_q = np.linalg.norm(query_vector)
            norm_e = np.linalg.norm(emb)
            sim = dot_val / (norm_q * norm_e) if norm_q > 0 and norm_e > 0 else 0.0
            similarities.append(sim)
            indices.append(i)

        if not similarities:
            return []

        top_k_sorted_args = np.argsort(similarities)[::-1][:k]
        results = []
        for arg in top_k_sorted_args:
            actual_idx = indices[arg]
            results.append(Document(page_content=self.texts[actual_idx], metadata=self.metadatas[actual_idx]))
        return results

class SimpleRetriever(BaseRetriever):
    vector_store: Any
    k: int = 3
    filename: str = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun = None
    ) -> List[Document]:
        return self.vector_store.similarity_search(query, k=self.k, filename=self.filename)

def get_vector_store() -> SimpleVectorStore:
    embedding_model = get_embedding_model()
    with _store_lock:
        if os.path.exists(PICKLE_DB_PATH):
            try:
                with open(PICKLE_DB_PATH, "rb") as f:
                    data = pickle.load(f)
                store = SimpleVectorStore(embedding_model)
                store.texts = data.get("texts", [])
                store.embeddings = data.get("embeddings", [])
                store.metadatas = data.get("metadatas", [])
                logger.info(f"Loaded vector store with {len(store.texts)} text chunks.")
                return store
            except Exception as e:
                logger.error(f"Failed to load vector store: {e}. Creating new store.")
    return SimpleVectorStore(embedding_model)

def save_vector_store(store: SimpleVectorStore):
    tmp_path = f"{PICKLE_DB_PATH}.tmp"
    with _store_lock:
        try:
            data = {
                "texts": store.texts,
                "embeddings": [list(map(float, emb)) for emb in store.embeddings],
                "metadatas": store.metadatas
            }
            with open(tmp_path, "wb") as f:
                pickle.dump(data, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, PICKLE_DB_PATH)
            logger.info("Saved vector store to disk successfully.")
        except Exception as e:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            logger.error(f"Failed to save vector store: {e}")
            raise e
