import os
import glob
from services.ake.builder.ingestion import MetadataExtractor, DocumentLoader, Chunker, Validator, Indexer
from services.ake.retrieval.vector_store import ChromaVectorStore
from services.ake.retrieval.embedding_service import EmbeddingService
from services.ake.core.schemas import DocumentMetadata, TextChunk

import time
import json
from datetime import datetime

def ingest_all():
    print("="*50)
    print("STARTING INCREMENTAL KNOWLEDGE INGESTION")
    print("="*50)
    start_time = time.time()
    
    base_dir = "data/knowledge_library"
    registry_path = "services/ake/builder/knowledge_registry.yaml"
    db_path = "data/ake_chroma_db"
    meta_path = os.path.join(base_dir, "metadata.json")
    
    vector_store = ChromaVectorStore(persist_directory=db_path)
    embedding_service = EmbeddingService()
    
    extractor = MetadataExtractor(registry_path)
    loader = DocumentLoader(extractor)
    chunker = Chunker(chunk_size=400, overlap=50)
    validator = Validator()
    indexer = Indexer(vector_store)
    
    db_docs_meta = indexer.get_indexed_documents_metadata()
    indexed_docs = indexer.get_indexed_documents() # doc_id -> hash
    print(f"Found {len(indexed_docs)} previously indexed documents.")
    
    search_pattern = os.path.join(base_dir, "**", "*.pdf")
    pdf_files = glob.glob(search_pattern, recursive=True)
    
    fs_docs = {} # doc_id -> filepath
    
    metrics = {
        "Documents Found": len(pdf_files),
        "Documents Indexed": 0,
        "Documents Updated": 0,
        "Documents Skipped": 0,
        "Documents Removed": 0,
        "Chunks Added": 0,
        "Chunks Removed": 0,
        "Total Chunk Size": 0
    }
    
    # Process Filesystem
    for filepath in pdf_files:
        try:
            doc = loader.load(filepath)
            doc_hash = doc["metadata"]["document_hash"]
            doc_id = doc["metadata"]["document_id"]
            fs_docs[doc_id] = filepath
            
            # Check if identical hash exists anywhere (unchanged)
            if doc_hash in indexed_docs.values():
                old_meta = db_docs_meta.get(doc_id, {})
                if old_meta.get("organization") == doc["metadata"]["organization"]:
                    print(f"[-] SKIPPED (Unchanged): {filepath}")
                    metrics["Documents Skipped"] += 1
                    continue
                else:
                    print(f"[!] METADATA CHANGED for {filepath}: {old_meta.get('organization')} -> {doc['metadata']['organization']}")
                    indexer.delete_document(doc_id)
                    metrics["Documents Updated"] += 1
                
            print(f"[+] PROCESSING: {filepath}")
            chunks = chunker.chunk(doc)
            
            for chunk in chunks:
                chunk.embedding = embedding_service.generate_embedding(chunk.text)
                metrics["Total Chunk Size"] += len(chunk.text)
                
            if not validator.validate(chunks):
                print(f"    [!] VALIDATION FAILED for {filepath}. Skipping.")
                continue
                
            indexer.index(chunks)
            
            print(f"    -> Indexed {len(chunks)} chunks. Metadata: {doc['metadata']['organization']} - {doc['metadata']['document_type']}")
            metrics["Documents Indexed"] += 1
            metrics["Chunks Added"] += len(chunks)
            
        except Exception as e:
            print(f"    [!] ERROR processing {filepath}: {e}")
            
    # Cleanup Orphans (Deleted or Modified files)
    for db_doc_id in list(indexed_docs.keys()):
        # If a db_doc_id is not in our current filesystem pass, it was deleted or modified
        if db_doc_id not in fs_docs:
            print(f"[-] REMOVING ORPHAN/DELETED: {db_doc_id}")
            # We don't have exact chunk counts for removal easily accessible without a query, 
            # so we'll just track document removals.
            indexer.delete_document(db_doc_id)
            metrics["Documents Removed"] += 1

    end_time = time.time()
    
    # Finalize Metrics
    avg_size = metrics["Total Chunk Size"] / metrics["Chunks Added"] if metrics["Chunks Added"] > 0 else 0
    
    print("="*50)
    print("INGESTION COMPLETE")
    print(f"Documents Found:   {metrics['Documents Found']}")
    print(f"Documents Indexed: {metrics['Documents Indexed']}")
    print(f"Documents Skipped: {metrics['Documents Skipped']}")
    print(f"Documents Removed: {metrics['Documents Removed']}")
    print(f"Total Chunks Added:{metrics['Chunks Added']}")
    print(f"Average Chunk Size:{avg_size:.2f} chars")
    print(f"Total Time:        {end_time - start_time:.2f}s")
    print("="*50)
    
    # Update metadata.json
    try:
        with open(meta_path, 'r') as f:
            meta = json.load(f)
    except Exception:
        meta = {"version": "1.0.0"}
        
    meta["generation_date"] = datetime.utcnow().isoformat() + "Z"
    meta["document_count"] = metrics["Documents Found"]
    meta["chunk_count"] = vector_store.get_stats().get("total_chunks", 0)
    
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=4)

if __name__ == "__main__":
    ingest_all()
