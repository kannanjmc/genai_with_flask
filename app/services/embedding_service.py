import chromadb
import numpy as np
from typing import List


class EmbeddingService:
    """Service for generating embeddings using ChromaDB's built-in embedding function"""
    
    def __init__(self):
        # Use ChromaDB's default embedding function
        self.embedding_function = chromadb.utils.embedding_functions.DefaultEmbeddingFunction()
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        embedding = self.embedding_function([text])[0]
        # Convert to list if it's a numpy array, otherwise return as-is
        if isinstance(embedding, np.ndarray):
            return embedding.tolist()
        return list(embedding) if not isinstance(embedding, list) else embedding
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts"""
        embeddings = self.embedding_function(texts)
        # Convert to list if they are numpy arrays
        result = []
        for emb in embeddings:
            if isinstance(emb, np.ndarray):
                result.append(emb.tolist())
            else:
                result.append(list(emb) if not isinstance(emb, list) else emb)
        return result
    
    def generate_query_embedding(self, query: str) -> List[float]:
        """Generate embedding for user query"""
        return self.generate_embedding(query)
