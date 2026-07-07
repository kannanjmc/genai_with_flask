import re
from typing import Optional, List


class InputValidator:
    """Input validation and sanitization"""
    
    @staticmethod
    def validate_file_type(filename: str, allowed_types: List[str]) -> bool:
        """Validate file type"""
        file_ext = filename.split('.')[-1].lower()
        return file_ext in allowed_types
    
    @staticmethod
    def validate_file_size(file_size: int, max_size_mb: int = 10) -> bool:
        """Validate file size (in bytes)"""
        max_size_bytes = max_size_mb * 1024 * 1024
        return file_size <= max_size_bytes
    
    @staticmethod
    def validate_query(query: str, min_length: int = 3, max_length: int = 1000) -> bool:
        """Validate user query"""
        query = query.strip()
        return min_length <= len(query) <= max_length
    
    @staticmethod
    def sanitize_input(text: str) -> str:
        """Sanitize user input to prevent injection attacks"""
        # Remove potentially dangerous characters
        text = re.sub(r'[<>]', '', text)
        # Limit length
        return text[:2000]


class OutputValidator:
    """Output validation and safety checks"""
    
    @staticmethod
    def check_for_hallucinations(response: str, context: str) -> dict:
        """Basic check for potential hallucinations"""
        response_lower = response.lower()
        
        # Check for uncertainty indicators
        uncertainty_phrases = [
            "i don't know",
            "i'm not sure",
            "i cannot",
            "no information",
            "not mentioned"
        ]
        
        has_uncertainty = any(phrase in response_lower for phrase in uncertainty_phrases)
        
        # Check if response is too vague
        vague_indicators = [
            "possibly",
            "might be",
            "could be",
            "perhaps"
        ]
        
        is_vague = any(indicator in response_lower for indicator in vague_indicators)
        
        return {
            "has_uncertainty": has_uncertainty,
            "is_vague": is_vague,
            "confidence": "low" if (has_uncertainty or is_vague) else "medium"
        }
    
    @staticmethod
    def validate_response_length(response: str, min_length: int = 10, max_length: int = 5000) -> bool:
        """Validate response length"""
        return min_length <= len(response.strip()) <= max_length
    
    @staticmethod
    def check_for_malicious_content(response: str) -> bool:
        """Check for potentially malicious content"""
        malicious_patterns = [
            r'<script.*?>.*?</script>',
            r'javascript:',
            r'onerror=',
            r'onload='
        ]
        
        for pattern in malicious_patterns:
            if re.search(pattern, response, re.IGNORECASE):
                return True
        
        return False


class Guardrails:
    """Main guardrails class for input/output safety"""
    
    def __init__(self):
        self.input_validator = InputValidator()
        self.output_validator = OutputValidator()
    
    def validate_input(self, query: str) -> tuple[bool, Optional[str]]:
        """Validate user input"""
        # Sanitize input
        sanitized_query = self.input_validator.sanitize_input(query)
        
        # Validate query
        if not self.input_validator.validate_query(sanitized_query):
            return False, "Invalid query. Must be between 3 and 1000 characters."
        
        return True, sanitized_query
    
    def validate_output(self, response: str, context: str = "") -> tuple[bool, dict]:
        """Validate model output"""
        validation_results = {
            "length_valid": self.output_validator.validate_response_length(response),
            "has_malicious_content": self.output_validator.check_for_malicious_content(response),
            "hallucination_check": self.output_validator.check_for_hallucinations(response, context)
        }
        
        is_valid = (
            validation_results["length_valid"] and
            not validation_results["has_malicious_content"]
        )
        
        return is_valid, validation_results
