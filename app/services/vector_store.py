import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import List, Dict, Optional
from app.core.config import settings


class VectorStoreService:
    """Service for managing vector database with ChromaDB"""
    
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        self.collection = self._get_or_create_collection()
    
    def _get_or_create_collection(self):
        """Get or create the collection"""
        try:
            collection = self.client.get_collection(
                name=settings.CHROMA_COLLECTION_NAME
            )
        except:
            collection = self.client.create_collection(
                name=settings.CHROMA_COLLECTION_NAME,
                metadata={"description": "Document chunks for semantic search"}
            )
        return collection
    
    def add_documents(self, chunks: List[Dict], embeddings: List[List[float]]):
        """Add document chunks to vector store"""
        if not chunks or not embeddings:
            return
        
        ids = [f"{chunk['metadata']['source']}_chunk_{chunk['metadata']['chunk_index']}" 
               for chunk in chunks]
        documents = [chunk['content'] for chunk in chunks]
        metadatas = [chunk['metadata'] for chunk in chunks]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
    
    def similarity_search(self, query_embedding: List[float], n_results: int = None) -> List[Dict]:
        """Perform similarity search"""
        if n_results is None:
            n_results = settings.TOP_K_RESULTS
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        formatted_results = []
        for i in range(len(results['ids'][0])):
            formatted_results.append({
                'id': results['ids'][0][i],
                'content': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
                'distance': results['distances'][0][i] if 'distances' in results else None
            })
        
        return formatted_results
    
    def reset_collection(self):
        """Reset the collection"""
        self.client.delete_collection(settings.CHROMA_COLLECTION_NAME)
        self.collection = self._get_or_create_collection()
    
    def get_collection_stats(self) -> Dict:
        """Get collection statistics"""
        return {
            'name': self.collection.name,
            'count': self.collection.count(),
            'metadata': self.collection.metadata
        }
