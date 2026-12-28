import time
from typing import List, Dict, Any
from sentence_transformers import CrossEncoder
from services.ake.core.schemas import TextChunk
from services.ake.retrieval.interfaces import VectorStore

class HybridRetriever:
    """Handles hybrid search (metadata + semantic) and cross-encoder re-ranking."""
    
    def __init__(self, vector_store: VectorStore, embedding_service):
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self._reranker = None
        
    @property
    def reranker(self):
        if self._reranker is None:
            # Lightweight cross-encoder explicitly on CPU for stability.
            # Try loading from local cache first to avoid slow network checks/retries.
            try:
                self._reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512, device="cpu", local_files_only=True)
            except Exception:
                self._reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', max_length=512, device="cpu")
        return self._reranker
        
    def _normalize_crop(self, raw_crop: str) -> str:
        """Normalizes raw CNN labels to canonical crop names using the Knowledge Registry."""
        if not raw_crop:
            return ""
            
        import yaml
        import os
        
        registry_path = os.path.join(os.path.dirname(__file__), '..', 'builder', 'knowledge_registry.yaml')
        raw_lower = raw_crop.lower().replace('_', ' ').replace('(', '').replace(')', '')
        
        if os.path.exists(registry_path):
            with open(registry_path, 'r') as f:
                data = yaml.safe_load(f)
                crops = data.get('crops', {})
                
                for crop_key, crop_data in crops.items():
                    if crop_key.lower() in raw_lower:
                        return crop_key.title()
                    for alias in crop_data.get('aliases', []):
                        if alias.lower() in raw_lower:
                            return crop_key.title()
                            
        # Hardcoded fallback mappings based on ChromaDB indexing
        if 'cherry' in raw_lower: return 'Cherry'
        if 'corn' in raw_lower or 'maize' in raw_lower: return 'Corn'
        if 'orange' in raw_lower or 'citrus' in raw_lower: return 'Orange'
        if 'pepper' in raw_lower: return 'Pepper'
        
        # If no match, capitalize first letter
        return raw_crop.replace('_', ' ').title()
        
    def retrieve(self, crop: str, disease: str, query: str, top_k_initial: int = 20, top_k_final: int = 5) -> Dict[str, Any]:
        """
        Executes the full retrieval pipeline with crop filtering, disease ranking signals, and telemetry.
        """
        start_time = time.time()
        trace = []
        
        # Normalize the crop label
        normalized_crop = self._normalize_crop(crop)
        
        # 1. Query Embedding
        query_emb = self.embedding_service.generate_embedding(query)
        
        # 2. Hybrid Search (Metadata Filter + Semantic)
        # We enforce a hard filter on crop. To maintain legacy compatibility, we also allow "Unknown".
        filters = None
        if normalized_crop:
            # Chroma DB supports $or operator
            filters = {"$or": [{"crop": normalized_crop}, {"crop": "Unknown"}]}
            trace.append(f"[Retrieval] Applied normalized crop hard-filter: {normalized_crop} (Original: {crop})")
        else:
            trace.append("[Retrieval] No crop filter applied.")
            
        initial_results = self.vector_store.search(query_emb, top_k=top_k_initial, filters=filters)
        trace.append(f"[Vector Search] Retrieved {len(initial_results)} initial chunks (K={top_k_initial}).")
        
        if not initial_results:
            return {
                "evidence": [],
                "trace": trace,
                "retrieval_time_ms": int((time.time() - start_time) * 1000)
            }
            
        # 3. Cross-Encoder Re-ranking with Disease Boost
        pairs = [[query, chunk.text] for chunk in initial_results]
        scores = self.reranker.predict(pairs)
        
        import math
        for i, chunk in enumerate(initial_results):
            sigmoid_score = 1 / (1 + math.exp(-scores[i]))
            
            # Disease-aware ranking signal (boost if chunk explicitly metadata-tags the disease)
            # Legacy chunks have disease=None or Unknown, but if registry matches it helps
            boost = 0.0
            if disease and chunk.metadata.disease and disease.lower() in chunk.metadata.disease.lower():
                boost = 0.15
                
            chunk.relevance_score = min(1.0, sigmoid_score + boost)
            
        # Sort by relevance_score descending
        ranked_results = sorted(initial_results, key=lambda x: x.relevance_score, reverse=True)
        
        # 4. Relevance Threshold & Diversity Filter (MMR style)
        final_results = []
        doc_counts = {}
        
        for chunk in ranked_results:
            if chunk.relevance_score < 0.2:
                trace.append(f"  [Rerank] Dropped chunk {chunk.metadata.chunk_id} (Score: {chunk.relevance_score:.3f} < 0.2)")
                continue
                
            doc_name = chunk.metadata.source_file
            if doc_counts.get(doc_name, 0) >= 2:
                trace.append(f"  [Diversity] Dropped chunk {chunk.metadata.chunk_id} (Doc limit reached for {doc_name})")
                continue
                
            final_results.append(chunk)
            doc_counts[doc_name] = doc_counts.get(doc_name, 0) + 1
            trace.append(f"  [Selected] Chunk {chunk.metadata.chunk_id} from {doc_name} (Score: {chunk.relevance_score:.3f})")
            
            if len(final_results) >= top_k_final:
                break
                
        sources = list(doc_counts.keys())
        trace.append(f"[Final] Selected {len(final_results)} chunks from {len(sources)} distinct sources: {', '.join(sources)}.")
        
        # Calculate Extended Metrics
        avg_score = sum(c.relevance_score for c in final_results) / len(final_results) if final_results else 0.0
        orgs = {c.metadata.organization for c in final_results}
        avg_auth = sum(c.metadata.authority_score for c in final_results) / len(final_results) if final_results else 0.0
        
        metrics = {
            "initial_candidate_count": top_k_initial,
            "candidates_after_crop_filtering": len(initial_results),
            "candidates_after_reranking": len(ranked_results),
            "candidates_after_diversity": len(final_results),
            "average_relevance_score": round(avg_score, 3),
            "source_diversity": len(sources),
            "organization_diversity": len(orgs),
            "average_authority_score": round(avg_auth, 2)
        }
        
        trace.append(f"[Metrics] Avg Score: {metrics['average_relevance_score']} | Org Diversity: {metrics['organization_diversity']} | Avg Authority: {metrics['average_authority_score']}")
        
        return {
            "evidence": final_results,
            "trace": trace,
            "metrics": metrics,
            "retrieval_time_ms": int((time.time() - start_time) * 1000)
        }
