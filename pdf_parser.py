from pypdf import PdfReader
from io import BytesIO
from langchain.text_splitter import RecursiveCharacterTextSplitter
import logging

logger = logging.getLogger("uvicorn")

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Takes raw bytes of a PDF file and extracts all text using pypdf.
    """
    text = ""
    try:
        pdf_file = BytesIO(file_bytes)
        reader = PdfReader(pdf_file)
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
        logger.info(f"Successfully extracted {len(text)} characters from PDF.")
        return text
    except Exception as e:
        logger.error(f"Failed to parse PDF: {str(e)}")
        raise e

def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """
    Splits text into smaller, overlapping chunks for embedding storage.
    """
    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_text(text)
        logger.info(f"Successfully split text into {len(chunks)} chunks.")
        return chunks
    except Exception as e:
        logger.error(f"Failed to split text: {str(e)}")
        raise e
