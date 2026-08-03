from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

class DocumentMetadata(BaseModel):
    """Rich metadata schema for RAG hybrid retrieval."""
    document_id: str = Field(default="legacy_doc_id", description="Stable unique identifier for the origin document")
    document_hash: str = Field(default="legacy_hash", description="SHA-256 fingerprint for incremental indexing")
    crop: str = Field(default="Unknown", description="The crop this document refers to (e.g., Tomato, Potato)")
    disease: Optional[str] = Field(default=None, description="The specific disease (e.g., Late Blight, Early Blight)")
    organization: str = Field(default="Unknown", description="Trusted organization name (e.g., ICAR, FAO)")
    document_type: str = Field(default="Legacy", description="Type of document (e.g., disease_management, ipm, production)")
    title: str = Field(default="Unknown Title", alias="document_title", description="The title of the document")
    page: int = Field(default=1, alias="page_number", description="Page number where the chunk was extracted")
    year: Optional[int] = Field(default=None, alias="publication_year", description="Year of publication")
    country: Optional[str] = Field(default=None, description="Country of origin")
    authority_score: float = Field(default=1.0, description="Organization trust score from registry")
    chunk_id: str = Field(..., description="Unique identifier for the chunk")
    section: Optional[str] = Field(default=None, description="Document section (e.g., Symptoms, Treatment)")
    source_file: str = Field(..., description="Filename of the origin document")
    
    class Config:
        populate_by_name = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict, removing None values for vector db compatibility."""
        return {k: v for k, v in self.dict(by_alias=False).items() if v is not None}

class TextChunk(BaseModel):
    """Represents a chunk of text with its metadata."""
    text: str = Field(..., description="The raw text content")
    metadata: DocumentMetadata
    embedding: Optional[List[float]] = None
    relevance_score: Optional[float] = None
    
class EvidenceOutput(BaseModel):
    """Schema for individual evidence pieces in the final output."""
    document_id: str
    organization: str
    title: str
    page: int
    authority_score: float
    retrieval_score: float
    text: str

class RetrievalMetadata(BaseModel):
    """Metadata regarding the retrieval process itself."""
    retrieved_chunk_count: int
    organizations_used: List[str]
    retrieval_time_ms: int
    generation_provider: str
    confidence_score: str
    
    # Extended metrics
    initial_candidate_count: Optional[int] = 0
    candidates_after_crop_filtering: Optional[int] = 0
    candidates_after_reranking: Optional[int] = 0
    candidates_after_diversity: Optional[int] = 0
    average_relevance_score: Optional[float] = 0.0
    source_diversity: Optional[int] = 0
    organization_diversity: Optional[int] = 0
    average_authority_score: Optional[float] = 0.0

class AgriculturalRecommendationSchema(BaseModel):
    """Strict JSON schema for the final RAG output."""
    disease_overview: str
    symptoms: str
    causes: str
    organic_treatment: str
    chemical_treatment: str
    ipm: str
    prevention: str
    farmer_advisory: str
    consensus: Optional[str] = None
    retrieval_metadata: RetrievalMetadata
    evidence: List[EvidenceOutput]
