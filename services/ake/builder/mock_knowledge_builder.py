import os
import sqlite3
from typing import List, Dict, Any
from services.ake.retrieval.vector_store import ChromaVectorStore
from services.ake.retrieval.embedding_service import EmbeddingService
from services.ake.core.schemas import TextChunk, DocumentMetadata

class MockKnowledgeBuilder:
    def __init__(self, db_path: str = "data/knowledge_registry.db", vector_dir: str = "data/ake_chroma_db"):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        self.registry_path = os.path.join(base_dir, db_path)
        self.vector_store = ChromaVectorStore(persist_directory=os.path.join(base_dir, vector_dir))
        self.embedding_service = EmbeddingService()
        
    def fetch_approved(self):
        with sqlite3.connect(self.registry_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM documents WHERE status = "APPROVED"')
            return [dict(row) for row in cursor.fetchall()]
            
    def index_approved(self):
        print("Starting Mock Download & Ingestion Pipeline...")
        documents = self.fetch_approved()
        
        all_chunks = []
        for i, doc in enumerate(documents):
            print(f"[{i+1}/{len(documents)}] Processing {doc['title']} ({doc['organization']})...")
            
            # Generate 3 chunks per document to simulate the document_parser and chunking_service
            for j in range(3):
                text_content = f"This is an excerpt from {doc['title']} by {doc['organization']}. "
                
                if doc['reference_level'] == 'CORE':
                    text_content += "As a CORE comprehensive manual, this provides detailed, authoritative treatment practices. "
                    text_content += f"It covers major topics like {doc['topics_covered']}. "
                else:
                    text_content += "As a SUPPLEMENTARY extension guide, this provides seasonal or regional advice. "
                    
                if "Tomato" in doc['title'] or "Potato" in doc['title']:
                    text_content += "Apply copper-based fungicide for Late Blight. Maintain proper row spacing."
                elif "Apple" in doc['title']:
                    text_content += "Apply captan for Apple Scab and prune diseased branches."
                elif "Maize" in doc['title'] or "Corn" in doc['title']:
                    text_content += "Use resistant hybrids for Common Rust and apply appropriate foliar fungicides."
                elif "Grape" in doc['title'] or "Cherry" in doc['title'] or "Peach" in doc['title']:
                    text_content += "Apply sulfur for Powdery Mildew and ensure good canopy management."
                elif "Citrus" in doc['title']:
                    text_content += "Apply copper sprays for Citrus Canker and control psyllid vectors for Greening."
                elif "Soil" in doc['title']:
                    text_content += "Ensure balanced NPK application based on soil testing to improve crop resilience."
                elif "IPM" in doc['title']:
                    text_content += "Implement biological controls like Ladybugs and crop rotation to minimize pesticide reliance."
                else:
                    text_content += f"Detailed management guidelines for {doc['topics_covered']}."

                metadata = DocumentMetadata(
                    source_file=doc['url'].split('/')[-1],
                    document_title=doc['title'],
                    organization=doc['organization'],
                    document_type=doc['document_type'],
                    reference_level=doc['reference_level'],
                    knowledge_category=doc['knowledge_category'],
                    publication_year=doc['publication_year'],
                    page_number=j+1,
                    section=f"Section {j+1}",
                    crop="Multiple" if "Global" in doc['title'] else doc['topics_covered'].split(',')[0],
                    chunk_id=f"{doc['doc_id']}_chunk_{j}"
                )
                
                chunk = TextChunk(
                    id=f"{doc['doc_id']}_chunk_{j}",
                    text=text_content,
                    metadata=metadata
                )
                all_chunks.append(chunk)
                
        print(f"Generated {len(all_chunks)} chunks. Creating embeddings...")
        texts = [c.text for c in all_chunks]
        embeddings = self.embedding_service.generate_embeddings_batch(texts)
        
        for c, emb in zip(all_chunks, embeddings):
            c.embedding = emb
            
        print("Upserting into ChromaDB...")
        self.vector_store.add_chunks(all_chunks)
        
        print("Indexing Complete. Updating registry status to INDEXED.")
        with sqlite3.connect(self.registry_path) as conn:
            cursor = conn.cursor()
            cursor.execute('UPDATE documents SET status = "INDEXED" WHERE status = "APPROVED"')
            conn.commit()

if __name__ == "__main__":
    builder = MockKnowledgeBuilder()
    builder.index_approved()
