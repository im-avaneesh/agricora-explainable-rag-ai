import os
import hashlib
import yaml
from typing import List, Dict, Any, Optional
from PyPDF2 import PdfReader
from pydantic import ValidationError

from services.ake.core.schemas import DocumentMetadata, TextChunk
from services.ake.retrieval.embedding_service import EmbeddingService
from services.ake.retrieval.vector_store import ChromaVectorStore

class MetadataExtractor:
    def __init__(self, registry_path: str):
        with open(registry_path, 'r') as f:
            self.registry = yaml.safe_load(f)
            
    def get_organization_score(self, org_name: str) -> float:
        orgs = self.registry.get('organizations', {})
        if org_name in orgs:
            return orgs[org_name].get('authority_score', 1.0)
        return 1.0
        
    def get_organization_country(self, org_name: str) -> Optional[str]:
        orgs = self.registry.get('organizations', {})
        if org_name in orgs:
            return orgs[org_name].get('country', None)
        return None

    def extract_from_path(self, filepath: str) -> Dict[str, Any]:
        """Extracts initial metadata based on file path and registry."""
        parts = filepath.split(os.sep)
        crop = parts[-3]
        doc_type = parts[-2]
        filename = parts[-1]
        
        name_without_ext = os.path.splitext(filename)[0]
        name_parts = name_without_ext.split('_', 1)
        
        org = name_parts[0] if len(name_parts) > 1 else "Unknown"
        title = name_parts[1].replace('_', ' ') if len(name_parts) > 1 else name_without_ext
        
        orgs = self.registry.get('organizations', {})
        matched_org = org
        for registered_org in orgs.keys():
            if registered_org.lower() == org.lower():
                matched_org = registered_org
                break
                
        # Resolve crop to canonical name via registry
        crop_canon = crop.capitalize()
        if crop.lower() in self.registry.get('crops', {}):
            crop_canon = crop.capitalize()
            
        return {
            "crop": crop_canon,
            "document_type": doc_type,
            "organization": matched_org,
            "title": title,
            "country": self.get_organization_country(matched_org),
            "authority_score": self.get_organization_score(matched_org),
            "source_file": filename
        }

class DocumentLoader:
    def __init__(self, extractor: MetadataExtractor):
        self.extractor = extractor
        
    def compute_hash(self, filepath: str) -> str:
        hasher = hashlib.sha256()
        with open(filepath, 'rb') as f:
            hasher.update(f.read())
        return hasher.hexdigest()
        
    def load(self, filepath: str) -> Dict[str, Any]:
        import re
        doc_hash = self.compute_hash(filepath)
        doc_id = f"doc_{doc_hash[:12]}"
        
        meta = self.extractor.extract_from_path(filepath)
        meta["document_id"] = doc_id
        meta["document_hash"] = doc_hash
        
        pages = []
        full_text = ""
        first_page_text = ""
        pdf_meta_str = ""
        
        if filepath.endswith('.pdf'):
            reader = PdfReader(filepath)
            
            # Extract PDF metadata for Priority 1
            if reader.metadata:
                pdf_meta_str = " ".join(str(v) for v in reader.metadata.values() if v)
                
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    pages.append({"page": i + 1, "text": text})
                    full_text += text + " "
                    if i == 0:
                        first_page_text = text
        else:
            # Fallback for plain text
            with open(filepath, 'r') as f:
                text = f.read()
                pages.append({"page": 1, "text": text})
                full_text += text
                first_page_text = text
                
        # Priority-based Robust Organization Detection
        if meta.get("organization") == "Unknown":
            orgs = self.extractor.registry.get('organizations', {})
            detected_org = None
            
            def check_match(org_name: str, search_text: str) -> bool:
                pattern = rf"\b{re.escape(org_name.lower())}\b"
                return bool(re.search(pattern, search_text.lower()))
                
            # Priority 1: PDF metadata (Author / Publisher / Subject)
            for org in orgs.keys():
                if check_match(org, pdf_meta_str):
                    detected_org = org
                    break
                    
            # Priority 2: Explicit organization names in the document title or first page
            if not detected_org:
                for org in orgs.keys():
                    if check_match(org, meta.get("title", "")) or check_match(org, first_page_text):
                        detected_org = org
                        break
                        
            # Priority 3: Regex-based whole-word matching within the document body
            if not detected_org:
                for org in orgs.keys():
                    if check_match(org, full_text):
                        detected_org = org
                        break
            
            if detected_org:
                meta["organization"] = detected_org
                meta["authority_score"] = self.extractor.get_organization_score(detected_org)
                meta["country"] = self.extractor.get_organization_country(detected_org)
        
        return {
            "metadata": meta,
            "pages": pages
        }

class Chunker:
    def __init__(self, chunk_size: int = 400, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
        
    def chunk(self, doc: Dict[str, Any]) -> List[TextChunk]:
        meta_dict = doc["metadata"]
        pages = doc["pages"]
        
        chunks = []
        chunk_counter = 0
        
        for page_data in pages:
            text = page_data["text"]
            page_num = page_data["page"]
            
            words = text.split()
            for i in range(0, len(words), self.chunk_size - self.overlap):
                chunk_words = words[i:i + self.chunk_size]
                if not chunk_words:
                    continue
                    
                chunk_text = " ".join(chunk_words)
                
                chunk_meta_dict = meta_dict.copy()
                chunk_meta_dict["page"] = page_num
                chunk_meta_dict["chunk_id"] = f"{meta_dict['document_id']}_c{chunk_counter}"
                
                try:
                    metadata_obj = DocumentMetadata(**chunk_meta_dict)
                    chunks.append(TextChunk(text=chunk_text, metadata=metadata_obj))
                    chunk_counter += 1
                except ValidationError as e:
                    print(f"Schema validation failed for chunk: {e}")
                    
        return chunks

class Validator:
    def validate(self, chunks: List[TextChunk]) -> bool:
        if not chunks:
            return False
            
        doc_ids = set()
        hashes = set()
        
        for chunk in chunks:
            if not chunk.text.strip():
                print(f"Validation Error: Empty chunk {chunk.metadata.chunk_id}")
                return False
            if not chunk.embedding:
                print(f"Validation Error: Missing embedding for {chunk.metadata.chunk_id}")
                return False
            
            # Verify required metadata exists
            if not chunk.metadata.document_id or not chunk.metadata.document_hash:
                print(f"Validation Error: Missing core ID/Hash in {chunk.metadata.chunk_id}")
                return False
                
            doc_ids.add(chunk.metadata.document_id)
            hashes.add(chunk.metadata.document_hash)
            
        if len(doc_ids) > 1:
            print("Validation Warning: Batch contains multiple document IDs.")
            
        return True

class Indexer:
    def __init__(self, vector_store: ChromaVectorStore):
        self.vector_store = vector_store
        
    def get_indexed_documents(self) -> Dict[str, str]:
        return self.vector_store.get_indexed_documents()
        
    def get_indexed_documents_metadata(self) -> Dict[str, Dict[str, Any]]:
        if hasattr(self.vector_store, "get_indexed_documents_metadata"):
            return self.vector_store.get_indexed_documents_metadata()
        
        # Fallback implementation
        results = self.vector_store.collection.get(include=['metadatas'])
        docs = {}
        for meta in results.get('metadatas', []):
            if meta:
                doc_id = meta.get('document_id')
                if doc_id:
                    docs[doc_id] = meta
        return docs
            
    def index(self, chunks: List[TextChunk]):
        if not chunks:
            return
        self.vector_store.add_chunks(chunks)

    def delete_document(self, document_id: str):
        self.vector_store.delete_by_document_id(document_id)
