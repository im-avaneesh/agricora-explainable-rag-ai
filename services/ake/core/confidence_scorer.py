from typing import List
from services.ake.core.schemas import TextChunk

class KnowledgeConfidenceScorer:
    """Calculates a deterministic confidence score based on retrieval metrics."""
    
    AUTHORITY_WEIGHTS = {
        "ICAR": 1.0,
        "FAO": 1.0,
        "USDA": 1.0,
        "IARI": 1.0,
        "KVK": 0.9,
        "TNAU": 0.8,
        "PAU": 0.8,
        "CABI": 0.9,
        "UC IPM": 0.9,
        "Penn State Extension": 0.9,
        "Unknown": 0.5
    }

    @staticmethod
    def calculate_score(retrieved_chunks: List[TextChunk]) -> str:
        """
        Calculates confidence on a 0-100 scale, returning a Star Rating.
        """
        if not retrieved_chunks:
            return "★ Very Low"

        # 1. Base Score (Max 40) - Average Re-rank Score
        # Assume re-rank scores are normalized between 0 and 1
        valid_scores = [c.relevance_score for c in retrieved_chunks if c.relevance_score is not None]
        avg_relevance = sum(valid_scores) / len(valid_scores) if valid_scores else 0
        base_score = min(40, int(avg_relevance * 40))

        # 2. Source Authority Diversity (Max 30)
        unique_orgs = set(c.metadata.organization for c in retrieved_chunks)
        authority_score = 0
        for org in unique_orgs:
            weight = KnowledgeConfidenceScorer.AUTHORITY_WEIGHTS.get(org, 0.5)
            authority_score += int(weight * 10)
        authority_score = min(30, authority_score)

        # 3. Volume Penalty/Bonus (Max 30)
        # +6 points for every highly relevant chunk (score > 0.6)
        highly_relevant = sum(1 for s in valid_scores if s > 0.6)
        volume_score = min(30, highly_relevant * 6)

        total_score = base_score + authority_score + volume_score

        if total_score >= 90:
            return "★★★★★ Very High"
        elif total_score >= 70:
            return "★★★★ High"
        elif total_score >= 50:
            return "★★★ Medium"
        elif total_score >= 30:
            return "★★ Low"
        else:
            return "★ Very Low"
