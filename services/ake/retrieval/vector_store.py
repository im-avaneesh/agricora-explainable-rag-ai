import chromadb
from chromadb.config import Settings
import os
from typing import List, Dict, Any
from services.ake.retrieval.interfaces import VectorStore
from services.ake.core.schemas import TextChunk, DocumentMetadata

class ChromaVectorStore(VectorStore):
    """ChromaDB implementation of the VectorStore interface."""
    
    def __init__(self, persist_directory: str):
        self.persist_directory = persist_directory
        os.makedirs(self.persist_directory, exist_ok=True)
        # Initialize chroma client
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection_name = "agricultural_knowledge"
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
    def add_chunks(self, chunks: List[TextChunk]) -> None:
        """Upsert chunks into ChromaDB."""
        if not chunks:
            return
            
        ids = [chunk.metadata.chunk_id for chunk in chunks]
        embeddings = [chunk.embedding for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [chunk.metadata.to_dict() for chunk in chunks]
        
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        
    def search(self, query_embedding: List[float], top_k: int = 5, filters: Dict[str, Any] = None) -> List[TextChunk]:
        """Perform semantic search, optionally pre-filtered by metadata."""
        
        # ChromaDB expects a specific syntax for filters, e.g. {"crop": "Tomato"}
        where_clause = filters if filters else None
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_clause,
            include=['documents', 'metadatas', 'embeddings', 'distances']
        )
        
        chunks = []
        if not results['ids'] or not results['ids'][0]:
            return chunks
            
        for i in range(len(results['ids'][0])):
            meta_dict = results['metadatas'][0][i]
            doc_meta = DocumentMetadata(**meta_dict)
            
            chunk = TextChunk(
                text=results['documents'][0][i],
                metadata=doc_meta,
                embedding=results['embeddings'][0][i] if results['embeddings'] else None
            )
            chunks.append(chunk)
            
        return chunks
        
    def get_stats(self) -> Dict[str, Any]:
        """Returns statistics about the vector store."""
        try:
            count = self.collection.count()
            # To get distinct organizations, we would need to query, but for now we just return the count.
            return {
                "total_chunks": count,
                "collection_name": self.collection_name,
                "persist_directory": self.persist_directory
            }
        except Exception:
            return {"total_chunks": 0}

    def get_indexed_documents(self) -> Dict[str, str]:
        """Returns a dict mapping document_id -> document_hash for all indexed chunks."""
        try:
            results = self.collection.get(include=['metadatas'])
            if not results or not results['metadatas']:
                return {}
            
            docs = {}
            for meta in results['metadatas']:
                if meta:
                    doc_id = meta.get('document_id', 'legacy_doc_id')
                    doc_hash = meta.get('document_hash', 'legacy_hash')
                    if doc_id != 'legacy_doc_id':
                        docs[doc_id] = doc_hash
            return docs
        except Exception:
            return {}
            
    def delete_by_document_id(self, document_id: str) -> None:
        """Deletes all chunks associated with a specific document_id."""
        try:
            self.collection.delete(where={"document_id": document_id})
        except Exception as e:
            print(f"Error deleting document {document_id}: {e}")
            
    def clear(self) -> None:
        """Deletes the entire collection."""
        try:
            self.client.delete_collection(name=self.collection_name)
            # Recreate empty collection
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            print(f"Error clearing collection: {e}")
