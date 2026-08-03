from typing import List, Dict, Any
import re
from services.ake.core.schemas import DocumentMetadata, TextChunk

class ChunkingService:
    """Splits raw page text into semantic chunks with overlapping boundaries."""
    
    def __init__(self, chunk_size: int = 1000, overlap: int = 150):
        self.chunk_size = chunk_size
        self.overlap = overlap
        
    def chunk_document(self, pages_data: List[Dict[str, Any]], base_metadata: DocumentMetadata) -> List[TextChunk]:
        """
        Takes parsed pages and chunks them, attaching specific page numbers and unique IDs.
        """
        all_chunks = []
        
        for page in pages_data:
            page_num = page['page_number']
            text = page['text']
            
            # Simple character-based overlap splitting
            # A more advanced implementation could use LangChain's RecursiveCharacterTextSplitter
            text_length = len(text)
            start = 0
            chunk_index = 0
            
            while start < text_length:
                end = start + self.chunk_size
                
                # If we are not at the end of the text, try to find a natural break (period, newline)
                if end < text_length:
                    # Look back up to 100 characters for a period or newline
                    break_point = text.rfind('.', start, end)
                    if break_point == -1:
                        break_point = text.rfind('\n', start, end)
                    
                    if break_point != -1 and break_point > start + (self.chunk_size // 2):
                        end = break_point + 1 # Include the period/newline
                
                chunk_text = text[start:end].strip()
                
                if len(chunk_text) > 50:
                    # Create a copy of the base metadata for this specific chunk
                    chunk_meta = base_metadata.copy(deep=True)
                    chunk_meta.page_number = page_num
                    chunk_meta.chunk_id = f"{base_metadata.source_file}_p{page_num}_c{chunk_index}"
                    
                    chunk = TextChunk(
                        text=chunk_text,
                        metadata=chunk_meta,
                        embedding=None
                    )
                    all_chunks.append(chunk)
                    chunk_index += 1
                
                # Move start forward, accounting for overlap
                start = end - self.overlap
                
        return all_chunks
