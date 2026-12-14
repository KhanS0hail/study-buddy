import os
import re
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from vector_db import get_vector_store, SimpleRetriever
import logging

logger = logging.getLogger("uvicorn")

def get_llm():
    """
    Returns ChatGroq if GROQ_API_KEY is present, otherwise falls back to ChatGoogleGenerativeAI.
    """
    load_dotenv(override=True)
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        logger.info(f"Using Groq LLM ({groq_model}).")
        return ChatGroq(model_name=groq_model, temperature=0, groq_api_key=groq_key)
    else:
        logger.info("Using Gemini Fallback LLM (gemma-4-31b-it).")
        return ChatGoogleGenerativeAI(model="gemma-4-31b-it", temperature=0)

def generate_rag_answer(question: str, filename: str = None) -> str:
    """
    Orchestrates vector database retrieval and LLM prompt generation to answer questions.
    """
    vector_store = get_vector_store()
    retriever = SimpleRetriever(vector_store=vector_store, k=5, filename=filename)
    llm = get_llm()

    template = """You are a helpful study assistant. Use the following pieces of retrieved context from the user's documents to answer the question. 
If you don't know the answer, just say that you don't know based on the documents. Keep the answer concise, clean, and highly educational.

Context from documents:
{context}

User's Question:
{question}

Helpful Answer:"""

    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt}
    )

    logger.info(f"Generating RAG answer for question: {question}")
    response = qa_chain.invoke({"query": question})

    result_text = response.get("result", "")
    if isinstance(result_text, list):
        result_text = result_text[-1].get("text", "")

    result_text = re.sub(r"<think>.*?</think>", "", str(result_text), flags=re.DOTALL)
    return result_text.strip()
