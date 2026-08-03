from typing import List, Optional
from services.ake.core.schemas import TextChunk
import re

class ConsensusEngine:
    """Deterministically identifies consensus across multiple trusted organizations based on evidence text."""
    
    @staticmethod
    def generate_consensus(retrieved_chunks: List[TextChunk]) -> Optional[str]:
        """
        Analyzes the chunks and attempts to build a consensus statement.
        This is a simple rule-based implementation; a robust implementation 
        could use NLP keyword extraction on the chunks.
        """
        if len(retrieved_chunks) < 2:
            return None
            
        orgs = set(c.metadata.organization for c in retrieved_chunks)
        if len(orgs) < 2:
            return None # No consensus if only one organization is present
            
        # Basic heuristic: Search for common treatment keywords across chunks from different orgs
        keywords = {
            "copper fungicide": 0,
            "mancozeb": 0,
            "crop rotation": 0,
            "pruning": 0,
            "remove infected leaves": 0
        }
        
        org_keyword_map = {k: set() for k in keywords}
        
        for chunk in retrieved_chunks:
            text_lower = chunk.text.lower()
            for kw in keywords:
                if kw in text_lower:
                    org_keyword_map[kw].add(chunk.metadata.organization)
                    
        # Find keywords supported by >= 2 orgs
        supported_treatments = []
        supporting_orgs_total = set()
        
        for kw, supporting_orgs in org_keyword_map.items():
            if len(supporting_orgs) >= 2:
                supported_treatments.append(kw)
                supporting_orgs_total.update(supporting_orgs)
                
        if not supported_treatments:
            return None
            
        org_list_str = ", ".join(list(supporting_orgs_total)[:3])
        treatment_list_str = " and ".join(supported_treatments)
        
        return f"{len(supporting_orgs_total)} trusted agricultural organizations (including {org_list_str}) recommend {treatment_list_str}."
