import os
import glob
import yaml
from collections import defaultdict
from services.ake.retrieval.vector_store import ChromaVectorStore
from services.ake.core.schemas import DocumentMetadata
from pydantic import ValidationError

def check_health():
    print("="*50)
    print("INDEX HEALTH CHECK")
    print("="*50)
    
    db_path = "data/ake_chroma_db"
    base_dir = "data/knowledge_library"
    registry_path = "services/ake/builder/knowledge_registry.yaml"
    
    with open(registry_path, 'r') as f:
        registry = yaml.safe_load(f)
        
    vector_store = ChromaVectorStore(persist_directory=db_path)
    try:
        results = vector_store.collection.get(include=['metadatas', 'embeddings'])
    except Exception as e:
        print(f"FAIL: Could not connect to ChromaDB: {e}")
        return
        
    if not results or not results['metadatas']:
        print("FAIL: Vector store is empty.")
        return
        
    metadatas = results['metadatas']
    embeddings = results['embeddings']
    
    # 1. Fetch filesystem docs
    search_pattern = os.path.join(base_dir, "**", "*.pdf")
    pdf_files = glob.glob(search_pattern, recursive=True)
    import hashlib
    def compute_hash(filepath: str) -> str:
        hasher = hashlib.sha256()
        with open(filepath, 'rb') as f:
            hasher.update(f.read())
        return hasher.hexdigest()
        
    fs_hashes = {compute_hash(f) for f in pdf_files}
    
    errors = []
    
    doc_hash_map = defaultdict(set)
    doc_id_map = defaultdict(set)
    
    for i, meta in enumerate(metadatas):
        chunk_id = meta.get("chunk_id", f"unknown_{i}")
        
        # Check Embeddings
        if embeddings is None or embeddings[i] is None or len(embeddings[i]) == 0:
            errors.append(f"Missing embedding for chunk {chunk_id}")
            
        # Check Schema completeness
        try:
            # We enforce by_alias to simulate our schema backwards compat
            doc_meta = DocumentMetadata(**meta)
        except ValidationError as e:
            errors.append(f"Metadata validation failed for chunk {chunk_id}: {e}")
            continue
            
        doc_id = doc_meta.document_id
        doc_hash = doc_meta.document_hash
        crop = doc_meta.crop
        disease = doc_meta.disease
        org = doc_meta.organization
        
        doc_hash_map[doc_id].add(doc_hash)
        doc_id_map[doc_hash].add(doc_id)
        
        # Check Orphans
        if doc_hash != "legacy_hash" and doc_hash not in fs_hashes:
            errors.append(f"Orphan chunk detected: {chunk_id} belongs to missing document {doc_id}")
            
        # Check Registry Consistency
        crop_lower = crop.lower()
        if crop_lower != "unknown" and crop_lower not in registry.get('crops', {}):
            errors.append(f"Registry mismatch: Crop '{crop}' not found in registry for chunk {chunk_id}")
            
        if crop_lower in registry.get('crops', {}):
            diseases = registry['crops'][crop_lower].get('diseases', {})
            if disease and disease not in diseases:
                errors.append(f"Registry mismatch: Disease '{disease}' not found in registry for crop {crop}")
                
        if org != "Unknown" and org not in registry.get('organizations', {}):
            # Also check legacy local preferred orgs for backward compat
            crop_orgs = registry.get('crops', {}).get(crop_lower, {}).get('preferred_organizations', [])
            if org not in registry.get('organizations', {}) and org not in crop_orgs:
                errors.append(f"Registry mismatch: Organization '{org}' not found in registry for chunk {chunk_id}")
                
    # Check Duplicates
    for d_id, hashes in doc_hash_map.items():
        if len(hashes) > 1:
            errors.append(f"Duplicate/Conflicting hashes for document ID {d_id}: {hashes}")
            
    for d_hash, ids in doc_id_map.items():
        if len(ids) > 1 and d_hash != "legacy_hash":
            errors.append(f"Duplicate/Conflicting document IDs for hash {d_hash}: {ids}")
            
    if errors:
        print("FAIL: Health check failed with the following errors:")
        for err in errors[:20]: # Limit output
            print(f" - {err}")
        if len(errors) > 20:
            print(f" ... and {len(errors) - 20} more errors.")
    else:
        print("PASS: Index is perfectly healthy!")
        
    print("="*50)

if __name__ == "__main__":
    check_health()
