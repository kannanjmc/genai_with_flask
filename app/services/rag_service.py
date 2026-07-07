import google.genai as genai
from typing import Optional
from app.core.config import settings
from app.services.retrieval_service import RetrievalService


class RAGService:
    """Service for Retrieval-Augmented Generation pipeline"""
    
    def __init__(self):
        self.client = genai.Client(api_key=settings.GEMINI_API_KEY)
        self.retrieval_service = RetrievalService()
    
    def _get_supported_model(self):
        """Get a supported Gemini model with fallback mechanism"""
        preferred_models = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-1.5-flash", "gemini-1.5-pro"]
        
        try:
            models = self.client.models.list()
            available_models = [model.name for model in models]
            
            for preferred in preferred_models:
                if any(preferred in model_name for model_name in available_models):
                    return preferred
            
            # Fallback to first available model
            for model in models:
                if "generateContent" in model.supported_actions:
                    return model.name.split("/")[-1]
            
            return "gemini-2.5-flash"
        except Exception:
            return "gemini-2.5-flash"
    
    def generate_response(self, query: str) -> Optional[str]:
        """Generate response using RAG pipeline"""
        try:
            # Step 1: Retrieve relevant context
            context = self.retrieval_service.retrieve_context(query)
            
            # Step 2: Construct prompt with context
            prompt = f"""
            Context from documents:
            {context}
            
            User Question: {query}
            
            Based on the provided context, answer the user's question. 
            If the context doesn't contain relevant information, say so clearly.
            Provide a comprehensive and accurate answer.
            """
            
            # Step 3: Generate response using LLM
            model_name = self._get_supported_model()
            response = self.client.models.generate_content(
                model=model_name,
                contents=prompt
            )
            
            return response.text.strip()
        
        except Exception as e:
            raise Exception(f"RAG generation error: {str(e)}")
    
    def generate_response_with_sources(self, query: str) -> dict:
        """Generate response with source citations"""
        try:
            # Retrieve relevant documents
            results = self.retrieval_service.retrieve_relevant_documents(query)
            
            if not results:
                return {
                    "answer": "No relevant documents found to answer your question.",
                    "sources": []
                }
            
            # Format context
            context = self.retrieval_service.retrieve_context(query)
            
            # Generate response
            prompt = f"""
            Context from documents:
            {context}
            
            User Question: {query}
            
            Based on the provided context, answer the user's question.
            If the context doesn't contain relevant information, say so clearly.
            """
            
            model_name = self._get_supported_model()
            response = self.client.models.generate_content(
                model=model_name,
                contents=prompt
            )
            
            # Extract unique sources
            sources = list(set([result['metadata']['source'] for result in results]))
            
            return {
                "answer": response.text.strip(),
                "sources": sources,
                "context_used": len(results)
            }
        
        except Exception as e:
            raise Exception(f"RAG generation with sources error: {str(e)}")
