import google.genai as genai
from typing import Dict, List, Optional
from app.core.config import settings
from app.services.rag_service import RAGService
from app.services.retrieval_service import RetrievalService


class DocumentAgent:
    """Agent-based reasoning system for document analysis"""
    
    def __init__(self):
        self.client = genai.Client(api_key=settings.GEMINI_API_KEY)
        self.rag_service = RAGService()
        self.retrieval_service = RetrievalService()
    
    def _get_supported_model(self):
        """Get a supported Gemini model"""
        preferred_models = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-1.5-flash", "gemini-1.5-pro"]
        
        try:
            models = self.client.models.list()
            available_models = [model.name for model in models]
            
            for preferred in preferred_models:
                if any(preferred in model_name for model_name in available_models):
                    return preferred
            
            return "gemini-2.5-flash"
        except Exception:
            return "gemini-2.5-flash"
    
    def plan(self, query: str) -> List[str]:
        """Planner agent: Decide the steps to answer the query"""
        prompt = f"""
        Analyze this user query: "{query}"
        
        Determine what steps are needed to answer this question effectively.
        Return a list of 2-4 specific steps.
        """
        
        try:
            model_name = self._get_supported_model()
            response = self.client.models.generate_content(
                model=model_name,
                contents=prompt
            )
            
            # Parse the response into steps
            steps_text = response.text.strip()
            steps = [step.strip() for step in steps_text.split('\n') if step.strip()]
            return steps[:4]  # Limit to 4 steps
        
        except Exception as e:
            # Fallback to default steps
            return [
                "Retrieve relevant documents",
                "Analyze the retrieved context",
                "Generate comprehensive answer",
                "Verify answer accuracy"
            ]
    
    def retrieve(self, query: str) -> str:
        """Retriever agent: Fetch context from knowledge base"""
        return self.retrieval_service.retrieve_context(query)
    
    def reason(self, query: str, context: str) -> str:
        """Reasoning agent: Analyze the content"""
        prompt = f"""
        User Question: {query}
        
        Context from documents:
        {context}
        
        Analyze this context and determine:
        1. What information is relevant to the question?
        2. Are there any contradictions or gaps in the information?
        3. What additional context might be needed?
        
        Provide a brief analysis.
        """
        
        try:
            model_name = self._get_supported_model()
            response = self.client.models.generate_content(
                model=model_name,
                contents=prompt
            )
            return response.text.strip()
        
        except Exception as e:
            return f"Reasoning analysis could not be completed: {str(e)}"
    
    def respond(self, query: str, reasoning: str) -> str:
        """Response agent: Generate final output"""
        prompt = f"""
        User Question: {query}
        
        Analysis: {reasoning}
        
        Based on the analysis above, provide a clear, comprehensive answer to the user's question.
        Structure your answer logically and cite the key points.
        """
        
        try:
            model_name = self._get_supported_model()
            response = self.client.models.generate_content(
                model=model_name,
                contents=prompt
            )
            return response.text.strip()
        
        except Exception as e:
            return f"Response generation failed: {str(e)}"
    
    def execute_agent_workflow(self, query: str) -> Dict:
        """Execute the complete agent workflow"""
        try:
            # Step 1: Plan
            steps = self.plan(query)
            
            # Step 2: Retrieve
            context = self.retrieve(query)
            
            # Step 3: Reason
            reasoning = self.reason(query, context)
            
            # Step 4: Respond
            final_answer = self.respond(query, reasoning)
            
            return {
                "query": query,
                "steps_planned": steps,
                "context_retrieved": context[:500] + "..." if len(context) > 500 else context,
                "reasoning": reasoning,
                "final_answer": final_answer,
                "status": "success"
            }
        
        except Exception as e:
            return {
                "query": query,
                "error": str(e),
                "status": "failed"
            }
