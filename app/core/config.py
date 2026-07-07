from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings"""
    
    # API Keys
    GEMINI_API_KEY: str = ""
    
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # Vector Database
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    CHROMA_COLLECTION_NAME: str = "documents"
    
    # Chunking
    CHUNK_SIZE: int = 200
    CHUNK_OVERLAP: int = 50
    
    # Retrieval
    TOP_K_RESULTS: int = 3
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
