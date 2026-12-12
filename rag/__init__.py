"""pdf-rag-qa: a small, readable Retrieval-Augmented Generation system for PDF documents."""

from .chunking import Chunk, chunk_document
from .loader import Document, load_pdf, load_pdfs
from .pipeline import Answer, RAGPipeline
from .retrievers import (
    BM25Retriever,
    EmbeddingRetriever,
    HybridRetriever,
    TfidfRetriever,
    make_retriever,
)

__all__ = [
    "Answer",
    "BM25Retriever",
    "Chunk",
    "Document",
    "EmbeddingRetriever",
    "HybridRetriever",
    "RAGPipeline",
    "TfidfRetriever",
    "chunk_document",
    "load_pdf",
    "load_pdfs",
    "make_retriever",
]
