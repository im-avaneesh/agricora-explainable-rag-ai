import sqlite3
import os
from typing import List, Dict, Any, Optional
from datetime import datetime

class KnowledgeRegistry:
    """SQLite-backed registry for tracking document discovery, review, and ingestion lifecycle."""
    
    def __init__(self, db_path: str = "data/knowledge_registry.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()
        
    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    organization TEXT NOT NULL,
                    url TEXT NOT NULL,
                    document_type TEXT,
                    reference_level TEXT,
                    knowledge_category TEXT,
                    topics_covered TEXT,
                    recommendation_reason TEXT,
                    topic TEXT,
                    publication_year INTEGER,
                    quality_score REAL,
                    status TEXT DEFAULT 'PENDING',
                    discovered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    checksum TEXT
                )
            ''')
            conn.commit()
            
    def add_candidate(self, metadata: Dict[str, Any]) -> bool:
        """Adds a discovered candidate to the registry if it doesn't already exist."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Check if URL already exists
            cursor.execute('SELECT doc_id FROM documents WHERE url = ?', (metadata['url'],))
            if cursor.fetchone():
                return False
                
            cursor.execute('''
                INSERT INTO documents (
                    doc_id, title, organization, url, document_type, reference_level, knowledge_category, topics_covered, recommendation_reason, topic, publication_year, quality_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                metadata['doc_id'],
                metadata['title'],
                metadata['organization'],
                metadata['url'],
                metadata.get('document_type', 'Manual'),
                metadata.get('reference_level', 'SUPPLEMENTARY'),
                metadata.get('knowledge_category', 'General'),
                metadata.get('topics_covered', ''),
                metadata.get('recommendation_reason', ''),
                metadata.get('topic', 'General'),
                metadata.get('publication_year'),
                metadata.get('quality_score', 0)
            ))
            conn.commit()
            return True
            
    def get_documents_by_status(self, status: str) -> List[Dict[str, Any]]:
        """Retrieves documents filtered by status (PENDING, APPROVED, DOWNLOADED, INDEXED)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM documents WHERE status = ? ORDER BY quality_score DESC', (status,))
            return [dict(row) for row in cursor.fetchall()]
            
    def update_status(self, doc_id: str, new_status: str, checksum: Optional[str] = None):
        """Updates the lifecycle status of a document."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            if checksum:
                cursor.execute('UPDATE documents SET status = ?, checksum = ? WHERE doc_id = ?', (new_status, checksum, doc_id))
            else:
                cursor.execute('UPDATE documents SET status = ? WHERE doc_id = ?', (new_status, doc_id))
            conn.commit()
            
    def get_stats(self) -> Dict[str, int]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT status, COUNT(*) FROM documents GROUP BY status')
            return {row[0]: row[1] for row in cursor.fetchall()}
