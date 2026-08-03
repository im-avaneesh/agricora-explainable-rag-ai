from typing import Dict, Any
import time
import os
from services.ake.retrieval.vector_store import ChromaVectorStore
from services.ake.retrieval.embedding_service import EmbeddingService
from services.ake.retrieval.retriever import HybridRetriever
from services.ake.generation.llm_service import MockGeminiProvider, OllamaProvider, GeminiProvider

from dotenv import load_dotenv

class AgriculturalKnowledgeEngine:
    """The main entry point for the AKE Phase 3."""
    
    def __init__(self, db_path: str = "data/ake_chroma_db"):
        load_dotenv() # Ensure .env is loaded
        
        self.vector_store = ChromaVectorStore(persist_directory=db_path)
        self.embedding_service = EmbeddingService()
        self.retriever = HybridRetriever(self.vector_store, self.embedding_service)
        
        # Determine provider
        api_key = os.getenv("GEMINI_API_KEY")
        
        if api_key and api_key != "your_key_here":
            self.llm_provider = GeminiProvider()
        else:
            provider_name = os.getenv("AKE_LLM_PROVIDER", "mock").lower()
            if provider_name == "ollama":
                self.llm_provider = OllamaProvider()
            else:
                self.llm_provider = MockGeminiProvider()
            
    def get_recommendation(self, crop: str, disease: str) -> Dict[str, Any]:
        """
        Executes the full Retrieval-Augmented Generation pipeline.
        Returns the structured JSON representation of the final recommendation.
        """
        query = f"Treatment and management of {disease} in {crop}"
        
        # 1. Retrieval + Reranking (Now with Threshold & MMR)
        retrieval_result = self.retriever.retrieve(
            crop=crop, 
            disease=disease, 
            query=query, 
            top_k_initial=20, 
            top_k_final=5
        )
        
        evidence = retrieval_result['evidence']
        trace = retrieval_result['trace']
        metrics = retrieval_result.get('metrics', {})
        retrieval_time = retrieval_result['retrieval_time_ms']
        
        # 2. Check Cache
        from services.history_tracker import HistoryTracker
        import hashlib
        
        prompt_version = "v1.1" # Version of the AKE prompt
        doc_hashes = sorted(list(set([getattr(c.metadata, 'document_hash', '') for c in evidence])))
        hash_str = "_".join(doc_hashes)
        
        raw_key = f"{crop}_{disease}_{prompt_version}_{hash_str}".lower().replace(" ", "_")
        cache_key = hashlib.md5(raw_key.encode()).hexdigest()
        
        history = HistoryTracker()
        cached = history.get_cached_recommendation(crop, disease, cache_key)
        if cached:
            cached['cached'] = True
            cached['retrieval_metadata']['retrieval_time_ms'] = retrieval_time
            print(f"[CACHE HIT] Returning cached recommendation for {crop} {disease}")
            return cached
            
        print(f"[CACHE MISS] Generating new recommendation for {crop} {disease}")
        
        # 3. Strict Generation
        llm_start = time.time()
        
        # Prompt logic is now handled internally by BaseProvider.format_prompt
        recommendation = self.llm_provider.generate(prompt=query, evidence=evidence, metrics=metrics)
        
        llm_latency = int((time.time() - llm_start) * 1000)
        
        # Inject retrieval time which the provider doesn't know about
        recommendation.retrieval_metadata.retrieval_time_ms = retrieval_time
        
        # 4. Return JSON dump for frontend compatibility
        output_dict = recommendation.dict()
        output_dict['trace'] = trace # Append trace for debugging
        output_dict['llm_latency_ms'] = llm_latency
        output_dict['cached'] = False
        
        # Do not cache failed generations or graceful degradation triggers if citations == 0
        if evidence and len(evidence) > 0 and output_dict.get('disease_overview') and "unable to find specific authoritative evidence" not in output_dict['disease_overview']:
            history.set_cached_recommendation(crop, disease, prompt_version, cache_key, output_dict)
            
        return output_dict

# Singleton instance for easy importing
ake_engine = AgriculturalKnowledgeEngine()
