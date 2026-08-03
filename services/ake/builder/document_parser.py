import fitz  # PyMuPDF
import os
import re
from typing import List, Dict, Any

class DocumentParser:
    """Extracts text and structural metadata from PDF documents."""
    
    @staticmethod
    def parse_pdf(file_path: str) -> List[Dict[str, Any]]:
        """
        Parses a PDF and returns a list of pages with extracted text.
        
        Returns:
            List of dicts containing 'page_number' and 'text'.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        pages_data = []
        try:
            doc = fitz.open(file_path)
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text("text")
                
                # Basic cleaning
                text = DocumentParser._clean_text(text)
                
                if len(text.strip()) > 50: # Ignore mostly empty pages
                    pages_data.append({
                        "page_number": page_num + 1,
                        "text": text
                    })
            doc.close()
        except Exception as e:
            print(f"Error parsing PDF {file_path}: {e}")
            
        return pages_data
        
    @staticmethod
    def _clean_text(text: str) -> str:
        """Removes excessive whitespace and fixes common PDF extraction artifacts."""
        # Replace multiple newlines with a single space or newline depending on context
        text = re.sub(r'\n+', '\n', text)
        # Remove multiple spaces
        text = re.sub(r'[ \t]+', ' ', text)
        # Remove hyphenation at the end of lines
        text = re.sub(r'-\n', '', text)
        return text.strip()
