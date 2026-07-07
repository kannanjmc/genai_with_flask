import os
import json
import yaml
from typing import Optional, List
from pathlib import Path
from PyPDF2 import PdfReader
import pandas as pd


class DocumentIngestionService:
    """Service for ingesting documents from various file formats"""
    
    @staticmethod
    def ingest_txt(file_path: str) -> str:
        """Ingest text file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    @staticmethod
    def ingest_pdf(file_path: str) -> str:
        """Ingest PDF file"""
        text = ""
        with open(file_path, 'rb') as file:
            pdf_reader = PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text()
        return text
    
    @staticmethod
    def ingest_csv(file_path: str) -> str:
        """Ingest CSV file"""
        df = pd.read_csv(file_path)
        return df.to_string()
    
    @staticmethod
    def ingest_excel(file_path: str) -> str:
        """Ingest Excel file"""
        df = pd.read_excel(file_path)
        return df.to_string()
    
    @staticmethod
    def ingest_json(file_path: str) -> str:
        """Ingest JSON file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return json.dumps(data, indent=2)
    
    @staticmethod
    def ingest_yaml(file_path: str) -> str:
        """Ingest YAML file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return yaml.dump(data, default_flow_style=False)
    
    @classmethod
    def ingest_file(cls, file_path: str) -> Optional[str]:
        """Ingest file based on its extension"""
        file_ext = Path(file_path).suffix.lower()
        
        ingestors = {
            '.txt': cls.ingest_txt,
            '.pdf': cls.ingest_pdf,
            '.csv': cls.ingest_csv,
            '.xlsx': cls.ingest_excel,
            '.xls': cls.ingest_excel,
            '.json': cls.ingest_json,
            '.yaml': cls.ingest_yaml,
            '.yml': cls.ingest_yaml,
        }
        
        ingestor = ingestors.get(file_ext)
        if ingestor:
            try:
                return ingestor(file_path)
            except Exception as e:
                raise ValueError(f"Error ingesting {file_ext} file: {str(e)}")
        
        raise ValueError(f"Unsupported file format: {file_ext}")
    
    @classmethod
    def ingest_directory(cls, directory: str) -> List[tuple]:
        """Ingest all supported files from a directory"""
        results = []
        supported_extensions = {'.txt', '.pdf', '.csv', '.xlsx', '.xls', '.json', '.yaml', '.yml'}
        
        for file_path in Path(directory).rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                try:
                    content = cls.ingest_file(str(file_path))
                    results.append((str(file_path), content))
                except Exception as e:
                    print(f"Failed to ingest {file_path}: {str(e)}")
        
        return results
