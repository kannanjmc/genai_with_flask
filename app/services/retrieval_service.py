from typing import List, Dict
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStoreService
from app.core.config import settings


class RetrievalService:
    """Service for intelligent document retrieval"""
    
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStoreService()
    
    def retrieve_relevant_documents(self, query: str, top_k: int = None) -> List[Dict]:
        """Retrieve most relevant documents based on query"""
        if top_k is None:
            top_k = settings.TOP_K_RESULTS
        
        # Generate query embedding
        query_embedding = self.embedding_service.generate_query_embedding(query)
        
        # Perform similarity search
        results = self.vector_store.similarity_search(query_embedding, n_results=top_k)
        
        return results
    
    def retrieve_context(self, query: str) -> str:
        """Retrieve and format context for RAG"""
        results = self.retrieve_relevant_documents(query)
        
        if not results:
            return "No relevant documents found."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(
                f"Document {i} (Source: {result['metadata']['source']}):\n"
                f"{result['content']}"
            )
        
        return "\n\n".join(context_parts)
