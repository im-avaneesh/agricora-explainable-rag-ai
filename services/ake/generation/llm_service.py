import json
import os
import requests
from typing import List, Dict, Any
from services.ake.generation.interfaces import GenerationProvider
from services.ake.core.schemas import AgriculturalRecommendationSchema, TextChunk, RetrievalMetadata, EvidenceOutput
from services.ake.core.confidence_scorer import KnowledgeConfidenceScorer
from services.ake.core.consensus_engine import ConsensusEngine
import time

class BaseProvider(GenerationProvider):
    """Base provider with shared logic for building prompts and evidence schemas."""
    
    def format_prompt(self, prompt: str, evidence: List[TextChunk]) -> str:
        """Builds a structured prompt forcing JSON output with inline citations."""
        evidence_text = ""
        for i, chunk in enumerate(evidence):
            # [1], [2], etc. for citations
            evidence_text += f"[{i+1}] Source: {chunk.metadata.organization} - {chunk.metadata.source_file}\n{chunk.text}\n\n"
            
        system_instruction = """
        You are an expert Agricultural Knowledge Engine.
        You MUST generate a highly professional, expert-level agricultural management plan using ONLY the provided evidence.
        Do NOT hallucinate external knowledge. If information is missing, output 'Information not available in current knowledge base.'
        
        CRITICAL GENERATION RULES:
        1. Write naturally, as if you are the domain expert writing a textbook or professional advisory.
        2. NEVER mention the retrieval process, the PDFs, or the documents themselves.
        3. NEVER use phrases like "Based on the evidence", "According to document [1]", "As described in the retrieved text", or "The evidence suggests".
        4. Do NOT summarize the documents. Synthesize the facts directly into your explanation.
        5. You MUST cite your sources seamlessly at the end of factual statements using inline tags (e.g., [1], [2]).
           Example: "Late blight is caused by Phytophthora infestans and spreads rapidly under cool, humid conditions.[1]"
        
        Respond ONLY with a valid JSON object strictly matching this schema:
        {
            "disease_overview": "string",
            "symptoms": "string",
            "causes": "string",
            "organic_treatment": "string",
            "chemical_treatment": "string",
            "ipm": "string",
            "prevention": "string",
            "farmer_advisory": "string"
        }
        """
        
        return f"{system_instruction}\n\nEVIDENCE:\n{evidence_text}\n\nUSER PROMPT: {prompt}"
        
    def build_evidence_outputs(self, evidence: List[TextChunk]) -> List[EvidenceOutput]:
        outputs = []
        for i, c in enumerate(evidence):
            outputs.append(
                EvidenceOutput(
                    document_id=c.metadata.document_id,
                    organization=c.metadata.organization,
                    title=c.metadata.title,
                    page=c.metadata.page,
                    authority_score=c.metadata.authority_score,
                    retrieval_score=round(c.relevance_score, 2) if c.relevance_score else 0.0,
                    text=f"[{i+1}] {c.text}"
                )
            )
        return outputs
        
    def _handle_empty_evidence(self, prompt: str = "") -> AgriculturalRecommendationSchema:
        # Extract disease and crop from the prompt assuming format "Treatment and management of {disease} in {crop}"
        disease = "the diagnosed condition"
        if "Treatment and management of " in prompt:
            parts = prompt.split("Treatment and management of ")[1].split(" in ")
            if len(parts) == 2:
                disease = f"{parts[0]} in {parts[1]}"
                
        empty_msg = (
            f"**Diagnosed Disease:** {disease}\n\n"
            "The current indexed Agricultural Knowledge Library does not yet contain authoritative references for this disease. "
            "Recommendations are intentionally withheld to avoid unsupported or hallucinated advice. "
            "Our system prioritizes trustworthy, evidence-based recommendations over fabricated ones."
        )
        return AgriculturalRecommendationSchema(
            disease_overview=empty_msg,
            symptoms=empty_msg,
            causes=empty_msg,
            organic_treatment=empty_msg,
            chemical_treatment=empty_msg,
            ipm=empty_msg,
            prevention=empty_msg,
            farmer_advisory=empty_msg,
            consensus=None,
            retrieval_metadata=RetrievalMetadata(
                retrieved_chunk_count=0,
                organizations_used=[],
                retrieval_time_ms=0,
                generation_provider=self.provider_name,
                confidence_score="★ Very Low"
            ),
            evidence=[]
        )

class GeminiProvider(BaseProvider):
    """Provider utilizing Google's Gemini API."""
    def __init__(self, model_name="gemini-flash-latest"):
        from google import genai
        self.model_name = model_name
        self.client = genai.Client() # Assumes GEMINI_API_KEY is in env
        
    @property
    def provider_name(self) -> str:
        return f"Gemini ({self.model_name})"
        
    def generate(self, prompt: str, evidence: List[TextChunk], metrics: Dict[str, Any] = None) -> AgriculturalRecommendationSchema:
        if not evidence:
            return self._handle_empty_evidence(prompt)
            
        full_prompt = self.format_prompt(prompt, evidence)
        
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=full_prompt,
                config={
                    "response_mime_type": "application/json"
                }
            )
            data = json.loads(response.text)
        except Exception as e:
            print(f"Gemini generation failed: {e}")
            return self._handle_empty_evidence(prompt)
            
        return self._build_schema(data, evidence, metrics)
        
    def _build_schema(self, data: dict, evidence: List[TextChunk], metrics: Dict[str, Any] = None) -> AgriculturalRecommendationSchema:
        orgs_used = list(set([c.metadata.organization for c in evidence]))
        confidence = KnowledgeConfidenceScorer.calculate_score(evidence)
        consensus = ConsensusEngine.generate_consensus(evidence)
        
        m = metrics or {}
        
        return AgriculturalRecommendationSchema(
            disease_overview=data.get('disease_overview', ''),
            symptoms=data.get('symptoms', ''),
            causes=data.get('causes', ''),
            organic_treatment=data.get('organic_treatment', ''),
            chemical_treatment=data.get('chemical_treatment', ''),
            ipm=data.get('ipm', ''),
            prevention=data.get('prevention', ''),
            farmer_advisory=data.get('farmer_advisory', ''),
            consensus=consensus,
            retrieval_metadata=RetrievalMetadata(
                retrieved_chunk_count=len(evidence),
                organizations_used=orgs_used,
                retrieval_time_ms=0,
                generation_provider=self.provider_name,
                confidence_score=confidence,
                initial_candidate_count=m.get('initial_candidate_count', 0),
                candidates_after_crop_filtering=m.get('candidates_after_crop_filtering', 0),
                candidates_after_reranking=m.get('candidates_after_reranking', 0),
                candidates_after_diversity=m.get('candidates_after_diversity', 0),
                average_relevance_score=m.get('average_relevance_score', 0.0),
                source_diversity=m.get('source_diversity', 0),
                organization_diversity=m.get('organization_diversity', 0),
                average_authority_score=m.get('average_authority_score', 0.0)
            ),
            evidence=self.build_evidence_outputs(evidence)
        )

class OllamaProvider(BaseProvider):
    """Local Ollama provider for offline/local generation."""
    def __init__(self, model_name="llama3.1"):
        self.model_name = model_name
        self.api_url = "http://localhost:11434/api/generate"
        
    @property
    def provider_name(self) -> str:
        return f"Ollama ({self.model_name})"
        
    def generate(self, prompt: str, evidence: List[TextChunk], metrics: Dict[str, Any] = None) -> AgriculturalRecommendationSchema:
        if not evidence:
            return self._handle_empty_evidence(prompt)
            
        full_prompt = self.format_prompt(prompt, evidence)
        
        payload = {
            "model": self.model_name,
            "prompt": full_prompt,
            "stream": False,
            "format": "json"
        }
        
        try:
            response = requests.post(self.api_url, json=payload)
            response.raise_for_status()
            data = json.loads(response.json()['response'])
        except Exception as e:
            print(f"Ollama generation failed: {e}")
            return self._handle_empty_evidence(prompt)
            
        return self._build_schema(data, evidence, metrics)
        
    def _build_schema(self, data: dict, evidence: List[TextChunk], metrics: Dict[str, Any] = None) -> AgriculturalRecommendationSchema:
        orgs_used = list(set([c.metadata.organization for c in evidence]))
        confidence = KnowledgeConfidenceScorer.calculate_score(evidence)
        consensus = ConsensusEngine.generate_consensus(evidence)
        
        m = metrics or {}
        
        return AgriculturalRecommendationSchema(
            disease_overview=data.get('disease_overview', ''),
            symptoms=data.get('symptoms', ''),
            causes=data.get('causes', ''),
            organic_treatment=data.get('organic_treatment', ''),
            chemical_treatment=data.get('chemical_treatment', ''),
            ipm=data.get('ipm', ''),
            prevention=data.get('prevention', ''),
            farmer_advisory=data.get('farmer_advisory', ''),
            consensus=consensus,
            retrieval_metadata=RetrievalMetadata(
                retrieved_chunk_count=len(evidence),
                organizations_used=orgs_used,
                retrieval_time_ms=0,
                generation_provider=self.provider_name,
                confidence_score=confidence,
                initial_candidate_count=m.get('initial_candidate_count', 0),
                candidates_after_crop_filtering=m.get('candidates_after_crop_filtering', 0),
                candidates_after_reranking=m.get('candidates_after_reranking', 0),
                candidates_after_diversity=m.get('candidates_after_diversity', 0),
                average_relevance_score=m.get('average_relevance_score', 0.0),
                source_diversity=m.get('source_diversity', 0),
                organization_diversity=m.get('organization_diversity', 0),
                average_authority_score=m.get('average_authority_score', 0.0)
            ),
            evidence=self.build_evidence_outputs(evidence)
        )

# Mock Provider kept for unit tests
class MockGeminiProvider(BaseProvider):
    @property
    def provider_name(self) -> str:
        return "Gemini-1.5-Pro (Mock)"
        
    def generate(self, prompt: str, evidence: List[TextChunk], metrics: Dict[str, Any] = None) -> AgriculturalRecommendationSchema:
        if not evidence:
            return self._handle_empty_evidence(prompt)
            
        data = {
            "disease_overview": "This is a severe fungal disease that rapidly affects the structural integrity of the crop under humid conditions.[1]",
            "symptoms": "Initial symptoms include dark, water-soaked lesions on the lower leaves, which eventually turn necrotic and spread to the stems.[1][2]",
            "causes": "The primary cause is pathogenic fungi, which readily spread through airborne spores and contaminated irrigation water.",
            "organic_treatment": "Application of concentrated neem oil extracts can suppress early fungal growth.",
            "chemical_treatment": "Apply copper-based fungicides immediately at the first sign of lesions to halt pathogen reproduction.[2]",
            "ipm": "Ensure proper row spacing to maximize airflow, maintain strict field sanitation, and implement a targeted fungicide rotation schedule.",
            "prevention": "Select resistant crop varieties and practice crop rotation with non-host species every two to three years.",
            "farmer_advisory": "Act quickly before the next significant rainfall, as prolonged leaf wetness will accelerate disease progression."
        }
        
        orgs_used = list(set([c.metadata.organization for c in evidence]))
        confidence = KnowledgeConfidenceScorer.calculate_score(evidence)
        consensus = ConsensusEngine.generate_consensus(evidence)
        
        m = metrics or {}
        
        return AgriculturalRecommendationSchema(
            disease_overview=data.get('disease_overview', ''),
            symptoms=data.get('symptoms', ''),
            causes=data.get('causes', ''),
            organic_treatment=data.get('organic_treatment', ''),
            chemical_treatment=data.get('chemical_treatment', ''),
            ipm=data.get('ipm', ''),
            prevention=data.get('prevention', ''),
            farmer_advisory=data.get('farmer_advisory', ''),
            consensus=consensus,
            retrieval_metadata=RetrievalMetadata(
                retrieved_chunk_count=len(evidence),
                organizations_used=orgs_used,
                retrieval_time_ms=0,
                generation_provider=self.provider_name,
                confidence_score=confidence,
                initial_candidate_count=m.get('initial_candidate_count', 0),
                candidates_after_crop_filtering=m.get('candidates_after_crop_filtering', 0),
                candidates_after_reranking=m.get('candidates_after_reranking', 0),
                candidates_after_diversity=m.get('candidates_after_diversity', 0),
                average_relevance_score=m.get('average_relevance_score', 0.0),
                source_diversity=m.get('source_diversity', 0),
                organization_diversity=m.get('organization_diversity', 0),
                average_authority_score=m.get('average_authority_score', 0.0)
            ),
            evidence=self.build_evidence_outputs(evidence)
        )
