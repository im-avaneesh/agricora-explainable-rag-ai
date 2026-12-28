from sentence_transformers import SentenceTransformer
from typing import List

class EmbeddingService:
    """Service to generate dense vector embeddings for text using local models."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        
    @property
    def model(self):
        """Lazy load the model to save memory if not immediately needed."""
        if self._model is None:
            # Setting device to cpu explicitly for broad compatibility and to avoid
            # Apple Silicon Metal shader compilation issues on MPS.
            # Try loading from local cache first to avoid slow network checks/retries
            try:
                self._model = SentenceTransformer(self.model_name, device="cpu", local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model
        
    def generate_embedding(self, text: str) -> List[float]:
        """Generate an embedding for a single string."""
        # Convert numpy array to list of floats
        return self.model.encode(text).tolist()
        
    def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a batch of strings."""
        embeddings = self.model.encode(texts)
        return [emb.tolist() for emb in embeddings]
