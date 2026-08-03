from abc import ABC, abstractmethod
from typing import List, Dict, Any
from services.ake.core.schemas import TextChunk

class VectorStore(ABC):
    """Abstract base class for Vector Database implementations."""
    
    @abstractmethod
    def add_chunks(self, chunks: List[TextChunk]) -> None:
        """Add a list of text chunks with embeddings and metadata to the vector store."""
        pass
        
    @abstractmethod
    def search(self, query_embedding: List[float], top_k: int = 5, filters: Dict[str, Any] = None) -> List[TextChunk]:
        """
        Search for the most similar chunks.
        Supports hybrid retrieval if metadata filters are provided.
        """
        pass
        
    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Returns statistics about the vector store (e.g., total documents, chunks)."""
        pass
        
    @abstractmethod
    def clear(self) -> None:
        """Completely drops the vector store (used for rebuilds)."""
        pass
