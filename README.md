# GenAI Document Assistant

A sophisticated document assistant built with FastAPI, Google Gemini API, and ChromaDB that implements Retrieval-Augmented Generation (RAG) with agent-based reasoning for intelligent document analysis.

## Features

- **Multi-Format Document Ingestion**: Support for TXT, PDF, CSV, Excel, JSON, YAML files
- **Semantic Search**: Vector-based similarity search using ChromaDB and sentence transformers
- **RAG Pipeline**: Context-aware responses using retrieved document chunks
- **Agent-Based Reasoning**: Multi-step AI agents (Planner, Retriever, Reasoning, Response)
- **Input/Output Guardrails**: Comprehensive validation and safety controls
- **FastAPI Backend**: RESTful API endpoints for document processing and querying
- **Scalable Architecture**: Modular design following enterprise best practices

## Project Structure

```
genai-doc-assistant/
├── app/
│   ├── api/
│   │   └── main.py              # FastAPI endpoints
│   ├── services/
│   │   ├── document_ingestion.py    # File format handling
│   │   ├── text_chunking.py        # Text chunking strategies
│   │   ├── embedding_service.py    # Embedding generation
│   │   ├── vector_store.py         # ChromaDB management
│   │   ├── retrieval_service.py    # Similarity search
│   │   └── rag_service.py          # RAG pipeline
│   ├── agents/
│   │   └── doc_agent.py            # Agent-based reasoning
│   ├── core/
│   │   └── config.py               # Configuration management
│   └── utils/
│       ├── guardrails.py           # Input/output validation
│       └── logger.py               # Logging configuration
├── data/
│   └── <inputfiles>                # Document storage
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variables template
├── .gitignore                      # Git ignore rules
└── README.md                       # This file
```

## Prerequisites

- Python 3.10 or higher
- Google Gemini API Key
- Virtual environment (recommended)

## Installation

### 1. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and add your Gemini API key:
```
GEMINI_API_KEY=your_actual_api_key_here
```

## Usage

### Start the Server

```bash
python -m uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

### API Endpoints

#### 1. Health Check
```bash
GET /health-check
```
Returns API status and vector store information.

#### 2. Upload Document
```bash
POST /upload-document
Content-Type: multipart/form-data
```
Upload a document for processing and indexing.

**Example:**
```bash
curl -X POST "http://localhost:8000/upload-document" \
  -F "file=@document.pdf"
```

#### 3. Ask Question
```bash
POST /ask-question
Content-Type: application/json
```
Ask questions about uploaded documents.

**Example:**
```bash
curl -X POST "http://localhost:8000/ask-question" \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main findings?", "use_agent": false}'
```

#### 4. Ingest Directory
```bash
POST /ingest-directory
Content-Type: application/json
```
Ingest all documents from a directory.

**Example:**
```bash
curl -X POST "http://localhost:8000/ingest-directory" \
  -H "Content-Type: application/json" \
  -d '{"directory_path": "./data"}'
```

#### 5. Vector Store Statistics
```bash
GET /vector-store-stats
```
Get current vector store statistics.

#### 6. Reset Vector Store
```bash
DELETE /reset-vector-store
```
Clear all documents from the vector store.

## Architecture Overview

### Step 1: Project Foundation
- Modular folder structure following best practices
- Configuration management with Pydantic
- Environment-based settings

### Step 2: User Interaction Layer
- FastAPI for REST API endpoints
- File upload handling with validation
- Query processing with guardrails

### Step 3: Document Ingestion
- Support for multiple file formats (TXT, PDF, CSV, Excel, JSON, YAML)
- Text extraction using appropriate libraries
- Error handling for corrupted files

### Step 4: Text Chunking
- Recursive character text splitter
- Configurable chunk size (200 tokens) and overlap (50 tokens)
- Semantic boundary preservation

### Step 5: Vector Knowledge Store
- ChromaDB for vector storage
- Sentence transformers for embeddings
- Persistent storage with metadata

### Step 6: Intelligent Retrieval
- Cosine similarity search
- Top-K result selection
- Context formatting for RAG

### Step 7: RAG Pipeline
- Vector search for relevant chunks
- Context injection into prompts
- LLM response generation with citations

### Step 8: Agent-Based Reasoning
- **Planner Agent**: Determines execution steps
- **Retriever Agent**: Fetches relevant context
- **Reasoning Agent**: Analyzes content
- **Response Agent**: Generates final answer

### Step 9: Reliability Controls
- Input validation (file type, size, query length)
- Output validation (length, malicious content)
- Hallucination detection
- Comprehensive logging

## Development Challenges and Solutions

### 1. Package Compatibility
**Challenge**: Integrating multiple AI libraries with different dependencies.

**Solution**: Used compatible versions and resolved conflicts systematically.

### 2. Vector Database Integration
**Challenge**: Choosing and implementing the right vector database.

**Solution**: Selected ChromaDB for its developer-friendly API and local deployment capability.

### 3. Agent Coordination
**Challenge**: Coordinating multiple AI agents effectively.

**Solution**: Implemented clear agent roles with structured workflow and fallback mechanisms.

### 4. Guardrails Implementation
**Challenge**: Balancing safety with functionality.

**Solution**: Multi-layered validation with configurable strictness levels.

### 5. Performance Optimization
**Challenge**: Ensuring fast response times with large document sets.

**Solution**: Efficient chunking strategies and optimized similarity search.

## Technical Considerations

### Scalability
- ChromaDB can be migrated to cloud solutions (Pinecone) for production
- FastAPI supports async operations for high concurrency
- Modular design allows horizontal scaling

### Security
- API keys stored in environment variables
- Input sanitization prevents injection attacks
- Output validation detects malicious content
- File size limits prevent DoS attacks

### Performance
- Embedding caching for repeated queries
- Configurable chunk sizes for memory management
- Efficient similarity search with ChromaDB
- Async operations for concurrent requests

### Monitoring
- Comprehensive logging system
- Health check endpoint for monitoring
- Vector store statistics endpoint
- Error tracking and reporting

## API Documentation

Once the server is running, visit:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Deployment

### Local Deployment
```bash
python -m uvicorn app.api.main:app --host 0.0.0.0 --port 8000
```

### Docker Deployment (Future)
```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Cloud Deployment
- Deploy to AWS, GCP, or Azure using container orchestration
- Use managed vector database services for production
- Implement load balancing for high availability

## Troubleshooting

### Common Issues

**"Module not found" errors**
- Ensure virtual environment is activated
- Install all dependencies: `pip install -r requirements.txt`

**"API key not valid" error**
- Verify GEMINI_API_KEY in .env file
- Check API key has proper permissions

**"Vector store connection failed"**
- Ensure ChromaDB persist directory exists
- Check file permissions on chroma_db directory

**"Document ingestion failed"**
- Verify file format is supported
- Check file is not corrupted
- Ensure file size is under 10MB limit

## Example Outputs

### Health Check Response
```json
{
  "status": "healthy",
  "message": "API is running and vector store is accessible",
  "vector_store_stats": {
    "total_chunks": 15,
    "collection_name": "documents"
  }
}
```

### Document Upload Response
```json
{
  "message": "Document uploaded and processed successfully",
  "filename": "sample_document.txt",
  "chunks_created": 8,
  "file_size": 2048
}
```

### Question Response (RAG Mode)
```json
{
  "answer": "The GenAI Document Assistant uses several key technologies: FastAPI for REST API, Google Gemini API for LLM capabilities, ChromaDB for vector storage, LangChain for RAG framework components, and Streamlit for web interface.",
  "sources": ["sample_document.txt"],
  "context_used": 3,
  "warning": null
}
```

### Question Response (Agent Mode)
```json
{
  "query": "What are the key features?",
  "steps_planned": [
    "Retrieve relevant documents about features",
    "Analyze the retrieved context",
    "Generate comprehensive answer",
    "Verify answer accuracy"
  ],
  "context_retrieved": "The GenAI Document Assistant includes multi-format document ingestion...",
  "reasoning": "The context mentions several key features including document ingestion, semantic search, RAG pipeline, agent-based reasoning, and guardrails. These features work together to provide intelligent document analysis.",
  "final_answer": "The key features of the GenAI Document Assistant include: 1) Multi-format document ingestion (PDF, TXT, CSV, Excel, JSON, YAML), 2) Semantic search using vector embeddings, 3) Context-aware responses using RAG pipeline, 4) Agent-based reasoning with multiple AI agents, and 5) Input/output validation and guardrails for safety.",
  "status": "success"
}
```

### Vector Store Statistics
```json
{
  "total_chunks": 15,
  "collection_name": "documents",
  "persist_directory": "./chroma_db",
  "chunk_size": 200,
  "chunk_overlap": 50
}
```

## Future Enhancements

- Streamlit web interface for easier interaction
- Support for additional file formats (DOCX, PPTX)
- Real-time document processing
- Multi-user support with authentication
- Advanced agent capabilities (web search, calculations)
- Integration with additional LLM providers
- Performance monitoring dashboard

## License

This project is created for educational purposes as part of a Generative AI and ML capstone project.

## Acknowledgments

- Google Gemini API for LLM capabilities
- ChromaDB for vector database
- LangChain for RAG framework components
- FastAPI for web framework
- Sentence Transformers for embeddings
