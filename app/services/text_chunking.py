from typing import List
from langchain.text_splitter import CharacterTextSplitter, RecursiveCharacterTextSplitter


class TextChunkingService:
    """Service for splitting text into chunks for semantic search"""
    
    def __init__(self, chunk_size: int = 200, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Use recursive character splitter for better semantic boundaries
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into chunks"""
        if not text or len(text.strip()) == 0:
            return []
        
        chunks = self.splitter.split_text(text)
        return chunks
    
    def chunk_documents(self, documents: List[tuple]) -> List[dict]:
        """Chunk multiple documents with metadata"""
        chunked_docs = []
        
        for file_path, content in documents:
            chunks = self.chunk_text(content)
            
            for i, chunk in enumerate(chunks):
                chunked_docs.append({
                    'content': chunk,
                    'metadata': {
                        'source': file_path,
                        'chunk_index': i,
                        'total_chunks': len(chunks)
                    }
                })
        
        return chunked_docs
