import os
from pprint import pprint
from dotenv import load_dotenv

# Ensure the .env file is loaded and we are using Gemini
load_dotenv()
if not os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY") == "your_key_here":
    print("ERROR: Real Gemini API key not found.")
    exit(1)
os.environ["AKE_LLM_PROVIDER"] = "gemini"

# Import AKE Engine
from services.ake.engine import AgriculturalKnowledgeEngine
from services.ake.generation.llm_service import GeminiProvider

class PatchedGeminiProvider(GeminiProvider):
    def generate(self, prompt, evidence, metrics=None):
        if not evidence:
            print("\n" + "="*50)
            print("EVIDENCE EMPTY: Returning Graceful Degradation")
            print("="*50 + "\n")
            return self._handle_empty_evidence(prompt)
            
        full_prompt = self.format_prompt(prompt, evidence)
        print("\n" + "="*50)
        print("EXACT PROMPT SENT TO GEMINI")
        print("="*50)
        print(full_prompt)
        print("="*50 + "\n")
        
        # Call original generator
        import json
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=full_prompt,
                config={"response_mime_type": "application/json"}
            )
            print("="*50)
            print("RAW GEMINI RESPONSE")
            print("="*50)
            print(response.text)
            print("="*50 + "\n")
            
            data = json.loads(response.text)
            return self._build_schema(data, evidence, metrics)
        except Exception as e:
            print(f"Error during Gemini Generation: {e}")
            return self._handle_empty_evidence()

def main():
    print("="*50)
    print("STARTING E2E RAG TRACE")
    print("="*50)
    
    crop = "Potato"
    disease = "Late Blight"
    print(f"CNN Prediction: {crop} -> {disease}\n")
    
    # Init Engine
    engine = AgriculturalKnowledgeEngine()
    
    # Patch Provider
    engine.llm_provider = PatchedGeminiProvider()
    
    # Get Recommendation
    recommendation = engine.get_recommendation(crop, disease)
    
    print("="*50)
    print("RETRIEVAL PIPELINE TRACE")
    print("="*50)
    for t in recommendation.get("trace", []):
        print(f"- {t}")
        
    print("\n" + "="*50)
    print("RETRIEVAL METRICS")
    print("="*50)
    meta = recommendation.get('retrieval_metadata', {})
    print(f"Initial candidate count: {meta.get('initial_candidate_count')}")
    print(f"Candidates after crop filtering: {meta.get('candidates_after_crop_filtering')}")
    print(f"Candidates after reranking: {meta.get('candidates_after_reranking')}")
    print(f"Candidates after diversity filtering: {meta.get('candidates_after_diversity')}")
    print(f"Average relevance score: {meta.get('average_relevance_score')}")
    print(f"Source diversity: {meta.get('source_diversity')}")
    print(f"Organization diversity: {meta.get('organization_diversity')}")
    print(f"Average authority score: {meta.get('average_authority_score')}")
        
    print("\n" + "="*50)
    print("FINAL SELECTED CHUNKS (EVIDENCE)")
    print("="*50)
    for idx, evidence in enumerate(recommendation.get('evidence', [])):
        print(f"Chunk {idx+1}:")
        print(f"  Doc ID: {evidence.get('document_id', 'Unknown')}")
        print(f"  Source: {evidence.get('organization')} - {evidence.get('title')}")
        print(f"  Score:  {evidence.get('retrieval_score')}")
        print(f"  Text:   {evidence.get('text')}\n")
        
    print("="*50)
    print("PARSED RECOMMENDATION (RENDERED)")
    print("="*50)
    print(f"Disease Overview:\n{recommendation.get('disease_overview')}\n")
    print(f"Symptoms:\n{recommendation.get('symptoms')}\n")
    print(f"Treatment (Chemical):\n{recommendation.get('chemical_treatment')}\n")
    print(f"Prevention:\n{recommendation.get('prevention')}\n")

if __name__ == "__main__":
    main()
