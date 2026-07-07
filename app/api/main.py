from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel
from typing import Optional, List
import os
import shutil
from pathlib import Path

from app.core.config import settings
from app.services.document_ingestion import DocumentIngestionService
from app.services.text_chunking import TextChunkingService
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStoreService
from app.services.rag_service import RAGService
from app.services.retrieval_service import RetrievalService
from app.agents.doc_agent import DocumentAgent
from app.utils.guardrails import Guardrails
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from app.utils.logger import logger


app = FastAPI(title="GenAI Document Assistant", version="1.0.0")


@app.get("/")
async def root():
    """Redirect root to API documentation"""
    return RedirectResponse(url="/docs")

# Initialize services
doc_ingestion = DocumentIngestionService()
text_chunking = TextChunkingService(
    chunk_size=settings.CHUNK_SIZE,
    chunk_overlap=settings.CHUNK_OVERLAP
)
embedding_service = EmbeddingService()
vector_store = VectorStoreService()
rag_service = RAGService()
retrieval_service = RetrievalService()
doc_agent = DocumentAgent()
guardrails = Guardrails()


class QueryRequest(BaseModel):
    query: str
    use_agent: bool = False


class DirectoryIngestRequest(BaseModel):
    directory_path: str


class HealthResponse(BaseModel):
    status: str
    message: str


@app.get("/health-check", response_model=HealthResponse)
async def health_check():
    """Health check endpoint - API is up and running, Status = 200"""
    try:
        # Check if vector store is accessible
        stats = vector_store.get_collection_stats()
        return HealthResponse(
            status="healthy",
            message=f"API is running. Vector store has {stats['count']} documents."
        )
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthResponse(
            status="degraded",
            message=f"API is running but vector store has issues: {str(e)}"
        )


@app.post("/upload-document")
async def upload_document(file: UploadFile = File(...)):
    """Upload document endpoint - Injecting data(files) to LLM Model"""
    
    # Validate file type
    allowed_types = ['txt', 'pdf', 'csv', 'xlsx', 'xls', 'json', 'yaml', 'yml']
    if not guardrails.input_validator.validate_file_type(file.filename, allowed_types):
        raise HTTPException(status_code=400, detail="Unsupported file type")
    
    # Validate file size (10MB max)
    file_content = await file.read()
    if not guardrails.input_validator.validate_file_size(len(file_content)):
        raise HTTPException(status_code=400, detail="File size exceeds 10MB limit")
    
    try:
        # Save file to data directory
        data_dir = Path("data")
        data_dir.mkdir(exist_ok=True)
        file_path = data_dir / file.filename
        
        with open(file_path, 'wb') as f:
            f.write(file_content)
        
        logger.info(f"File uploaded: {file.filename}")
        
        # Ingest document
        content = doc_ingestion.ingest_file(str(file_path))
        
        # Chunk the text
        chunks = text_chunking.chunk_text(content)
        
        # Generate embeddings
        embeddings = embedding_service.generate_embeddings(chunks)
        
        # Add to vector store
        chunked_docs = [{
            'content': chunk,
            'metadata': {
                'source': str(file_path),
                'chunk_index': i,
                'total_chunks': len(chunks)
            }
        } for i, chunk in enumerate(chunks)]
        
        vector_store.add_documents(chunked_docs, embeddings)
        
        logger.info(f"Document processed and added to vector store: {len(chunks)} chunks")
        
        return JSONResponse({
            "status": "success",
            "message": f"Document uploaded and processed successfully",
            "filename": file.filename,
            "chunks_created": len(chunks)
        })
    
    except Exception as e:
        logger.error(f"Document upload failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Document processing failed: {str(e)}")


@app.post("/ask-question")
async def ask_question(request: QueryRequest):
    """Ask question endpoint - Injecting data(prompt) to LLM Model"""
    
    # Validate input
    is_valid, result = guardrails.validate_input(request.query)
    if not is_valid:
        raise HTTPException(status_code=400, detail=result)
    
    sanitized_query = result
    
    try:
        if request.use_agent:
            # Use agent-based reasoning
            response = doc_agent.execute_agent_workflow(sanitized_query)
            
            # Validate output
            is_output_valid, validation_results = guardrails.validate_output(
                response.get("final_answer", "")
            )
            
            if not is_output_valid:
                logger.warning(f"Output validation failed: {validation_results}")
                response["warning"] = "Response validation failed"
            
            return JSONResponse(response)
        
        else:
            # Use standard RAG pipeline
            response = rag_service.generate_response_with_sources(sanitized_query)
            
            # Validate output
            is_output_valid, validation_results = guardrails.validate_output(
                response.get("answer", "")
            )
            
            if not is_output_valid:
                logger.warning(f"Output validation failed: {validation_results}")
                response["warning"] = f"Response validation failed: {validation_results}"
                # Don't block the response, just warn for development
            
            return JSONResponse(response)
    
    except Exception as e:
        logger.error(f"Question answering failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Question answering failed: {str(e)}")


@app.post("/ingest-directory")
async def ingest_directory(request: DirectoryIngestRequest):
    """Ingest all documents from a directory"""
    try:
        directory_path = request.directory_path
        if not os.path.exists(directory_path):
            raise HTTPException(status_code=404, detail="Directory not found")
        
        # Ingest all files
        documents = doc_ingestion.ingest_directory(directory_path)
        
        if not documents:
            return JSONResponse({
                "status": "success",
                "message": "No supported files found in directory"
            })
        
        # Process documents
        chunked_docs = text_chunking.chunk_documents(documents)
        
        # Generate embeddings
        texts = [doc['content'] for doc in chunked_docs]
        embeddings = embedding_service.generate_embeddings(texts)
        
        # Add to vector store
        vector_store.add_documents(chunked_docs, embeddings)
        
        logger.info(f"Directory ingested: {len(documents)} files, {len(chunked_docs)} chunks")
        
        return JSONResponse({
            "status": "success",
            "message": f"Directory ingested successfully",
            "files_processed": len(documents),
            "chunks_created": len(chunked_docs)
        })
    
    except Exception as e:
        logger.error(f"Directory ingestion failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Directory ingestion failed: {str(e)}")


@app.get("/vector-store-stats")
async def get_vector_store_stats():
    """Get vector store statistics"""
    try:
        stats = vector_store.get_collection_stats()
        return JSONResponse(stats)
    except Exception as e:
        logger.error(f"Failed to get vector store stats: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/reset-vector-store")
async def reset_vector_store():
    """Reset the vector store"""
    try:
        vector_store.reset_collection()
        logger.info("Vector store reset")
        return JSONResponse({
            "status": "success",
            "message": "Vector store reset successfully"
        })
    except Exception as e:
        logger.error(f"Failed to reset vector store: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.HOST, port=settings.PORT)
