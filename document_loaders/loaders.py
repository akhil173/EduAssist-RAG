from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from utils.config import get_config
from streamlit.runtime.uploaded_file_manager import UploadedFile
import os

class Loaders:
    @staticmethod
    def load_and_split_data(pdf_path: str) -> list[Document]:
        """Load PDF file and return split documents."""
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()

        return Loaders.__split_docs(docs)

    @staticmethod
    def __split_docs(docs: list[Document]) -> list[Document]:
        """Split documents using config chunk settings."""

        config = get_config()  # fetch from global config

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.rag_chunk_size,
            chunk_overlap=config.rag_chunk_overlap
        )

        return splitter.split_documents(docs)
    
def load_and_split_uploaded_docs(uploaded_files: list[UploadedFile]) -> list[Document]:
    os.makedirs("temp", exist_ok=True)

    docs = []
    for file in uploaded_files:
        temp_pdf = f"./temp/{file.name}-temp.pdf"
        with open(temp_pdf, "wb") as f:
            f.write(file.getvalue())

        docs.extend(Loaders.load_and_split_data(temp_pdf))
    
    return docs
