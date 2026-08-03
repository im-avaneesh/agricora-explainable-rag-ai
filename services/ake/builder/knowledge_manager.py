import argparse
import os
import glob
from typing import List
from services.ake.retrieval.vector_store import ChromaVectorStore
from services.ake.retrieval.embedding_service import EmbeddingService
from services.ake.builder.document_parser import DocumentParser
from services.ake.builder.chunking_service import ChunkingService
from services.ake.core.schemas import DocumentMetadata

class KnowledgeManager:
    """Manages the ingestion and synchronization of the Agricultural Knowledge Base."""
    
    def __init__(self, data_dir: str, db_dir: str):
        self.data_dir = data_dir
        self.vector_store = ChromaVectorStore(persist_directory=db_dir)
        self.embedding_service = EmbeddingService()
        self.chunking_service = ChunkingService()
        self.parser = DocumentParser()
        
    def rebuild(self):
        """Clears the existing vector store and rebuilds it from scratch."""
        print("Clearing existing Vector Store...")
        self.vector_store.clear()
        print("Vector Store cleared. Initiating full sync...")
        self.sync()
        
    def sync(self):
        """Processes all PDFs in the data directory and adds them to the vector store."""
        pdf_files = glob.glob(os.path.join(self.data_dir, "**/*.pdf"), recursive=True)
        if not pdf_files:
            print(f"No PDFs found in {self.data_dir}")
            return
            
        print(f"Found {len(pdf_files)} PDF(s) to process.")
        
        for file_path in pdf_files:
            file_name = os.path.basename(file_path)
            print(f"Processing: {file_name}...")
            
            # Simple heuristic for metadata assignment based on filename
            # In a full production system, this could be driven by a sidecar JSON or ML classification
            org = "Unknown"
            if "ICAR" in file_name.upper(): org = "ICAR"
            elif "FAO" in file_name.upper(): org = "FAO"
            elif "TNAU" in file_name.upper(): org = "TNAU"
            
            base_meta = DocumentMetadata(
                source_file=file_name,
                organization=org,
                document_type="Manual",
                language="en",
                # The following should ideally be parsed intelligently, but we set generic defaults
                chunk_id="temp" # overridden by chunking service
            )
            
            pages_data = self.parser.parse_pdf(file_path)
            print(f"  Extracted {len(pages_data)} valid pages.")
            
            chunks = self.chunking_service.chunk_document(pages_data, base_meta)
            print(f"  Created {len(chunks)} chunks. Generating embeddings...")
            
            # Generate embeddings in batch
            texts = [c.text for c in chunks]
            embeddings = self.embedding_service.generate_embeddings_batch(texts)
            
            for i, chunk in enumerate(chunks):
                chunk.embedding = embeddings[i]
                
            self.vector_store.add_chunks(chunks)
            print(f"  Successfully upserted {len(chunks)} vectors to ChromaDB.")
            
        print("Sync complete.")
        
    def stats(self):
        """Displays current statistics of the vector database."""
        stats = self.vector_store.get_stats()
        print("\n=== Agricultural Knowledge Engine (AKE) Stats ===")
        print(f"Embedding Model:   {self.embedding_service.model_name}")
        print(f"Vector Store path: {stats.get('persist_directory')}")
        print(f"Total Chunks:      {stats.get('total_chunks')}")
        print("===============================================\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agricultural Knowledge Engine - Manager")
    parser.add_argument("action", choices=["sync", "rebuild", "stats"], help="Action to perform")
    parser.add_argument("--data-dir", default="data/trusted_documents", help="Path to PDF documents")
    parser.add_argument("--db-dir", default="data/ake_chroma_db", help="Path to ChromaDB storage")
    
    args = parser.parse_args()
    
    # Set paths relative to project root regardless of where script is run
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    data_dir = os.path.join(base_dir, args.data_dir)
    db_dir = os.path.join(base_dir, args.db_dir)
    
    os.makedirs(data_dir, exist_ok=True)
    
    manager = KnowledgeManager(data_dir=data_dir, db_dir=db_dir)
    
    if args.action == "sync":
        manager.sync()
    elif args.action == "rebuild":
        manager.rebuild()
    elif args.action == "stats":
        manager.stats()
