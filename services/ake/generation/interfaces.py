from abc import ABC, abstractmethod
from typing import List, Dict, Any
from services.ake.core.schemas import AgriculturalRecommendationSchema, TextChunk

class GenerationProvider(ABC):
    """Abstract interface for LLM providers (Gemini, OpenAI, Ollama)."""
    
    @property
    @abstractmethod
    def provider_name(self) -> str:
        pass
        
    @abstractmethod
    def generate(self, prompt: str, evidence: List[TextChunk], metrics: Dict[str, Any] = None) -> AgriculturalRecommendationSchema:
        """
        Generates a strict JSON output validated by Pydantic based solely on the provided evidence.
        """
        pass
