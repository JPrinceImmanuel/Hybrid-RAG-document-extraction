import os
import pymupdf
from datetime import datetime
from keybert import KeyBERT
from PyPDF2 import PdfReader
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, RetrievalMode, QdrantVectorStore
import streamlit as st

class EmbeddingsManager:
    def __init__(
        self,
        dense_model_name: str = "BAAI/bge-small-en",
        sparse_model_name: str= "Qdrant/bm42-all-minilm-l6-v2-attentions",
        device: str = "mps",
        encode_kwargs: dict = {"normalize_embeddings": True},
        qdrant_url: str = st.secrets["QDRANT_URL"],    
        qdrant_api_key: str = st.secrets["QDRANT_API_KEY"],  
        collection_name: str = "vector_db",
    ):
        """
        Initializes the EmbeddingsManager with the specified model and Qdrant Cloud settings.
        """
        self.dense_model_name = dense_model_name
        self.sparse_model_name = sparse_model_name
        self.device = device
        self.encode_kwargs = encode_kwargs
        self.qdrant_url = qdrant_url
        self.qdrant_api_key = qdrant_api_key
        self.collection_name = collection_name

        self.dense_embeddings = HuggingFaceEmbeddings(
            model_name=self.dense_model_name,
            model_kwargs={"device": self.device},
            encode_kwargs=self.encode_kwargs,
        )

        self.sparse_embeddings = FastEmbedSparse(
            model = self.sparse_model_name
        )

    def create_embeddings(self, pdf_path: str):
        """
        Processes the PDF, creates embeddings, and stores them in Qdrant Cloud.
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"The file {pdf_path} does not exist.")

        loader = UnstructuredPDFLoader(pdf_path)
        docs = loader.load()
        doc_meta = pymupdf.open(pdf_path).metadata
        file_name = os.path.basename(pdf_path)
        upload_time = datetime.utcnow().isoformat()

        reader = PdfReader(pdf_path)
        texts = [page.extract_text() for page in reader.pages]
        full_text = "\n".join(t for t in texts if t)
        kw_model = KeyBERT()
        keywords = kw_model.extract_keywords(full_text, top_n = 5)
        tags = [kw[0] for kw in keywords]

        for doc in docs:
            doc.metadata.update(doc_meta)
            doc.metadata["upload_time"] = upload_time
            doc.metadata["file_name"] = file_name
            doc.metadata["tags"] = tags

        if not docs:
            raise ValueError("No documents were loaded from the PDF.")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=250
        )
        splits = text_splitter.split_documents(docs)
        if not splits:
            raise ValueError("No text chunks were created from the documents.")

        try:

            # ✅ Step 1: Initialize Qdrant with hybrid support
            qdrant_hybrid = QdrantVectorStore.from_documents(
                splits,
                collection_name=self.collection_name,
                embedding=self.dense_embeddings,
                sparse_embedding=self.sparse_embeddings,
                url=self.qdrant_url,
                api_key=self.qdrant_api_key,
                prefer_grpc=False,
                retrieval_mode = RetrievalMode.HYBRID,
                force_recreate=True,
            )

           
        except Exception as e:
            raise ConnectionError(f"Failed to connect to Qdrant Cloud: {e}")

        return "✅ Vector DB Successfully Created and Stored in Qdrant Cloud!"
