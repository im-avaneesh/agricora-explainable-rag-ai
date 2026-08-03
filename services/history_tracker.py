import sqlite3
import os
import json
import uuid
from datetime import datetime
from typing import Dict, Any, List

class HistoryTracker:
    def __init__(self, db_path: str = "data/history.db"):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.db_path = os.path.join(base_dir, db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()
        
    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Prediction History Table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT,
                    crop TEXT,
                    disease TEXT,
                    cnn_confidence REAL,
                    ake_confidence TEXT,
                    source_diversity INTEGER,
                    retrieval_latency_ms INTEGER,
                    llm_latency_ms INTEGER,
                    provider TEXT,
                    gradcam_path TEXT,
                    recommendation_json TEXT
                )
            ''')
            
            # Recommendation Cache Table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS recommendation_cache (
                    cache_key TEXT PRIMARY KEY,
                    crop TEXT,
                    disease TEXT,
                    kb_version TEXT,
                    timestamp TEXT,
                    recommendation_json TEXT
                )
            ''')
            conn.commit()
            
    def get_cached_recommendation(self, crop: str, disease: str, cache_key: str) -> Dict[str, Any]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT recommendation_json FROM recommendation_cache WHERE cache_key = ?", (cache_key,))
            row = cursor.fetchone()
            if row:
                return json.loads(row[0])
        return None
        
    def set_cached_recommendation(self, crop: str, disease: str, kb_version: str, cache_key: str, recommendation: Dict[str, Any]):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO recommendation_cache 
                (cache_key, crop, disease, kb_version, timestamp, recommendation_json)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                cache_key, crop, disease, kb_version, 
                datetime.utcnow().isoformat(), json.dumps(recommendation)
            ))
            conn.commit()
            
    def record_prediction(self, crop: str, disease: str, cnn_conf: float, recommendation: Dict[str, Any], gradcam_path: str = "") -> str:
        record_id = str(uuid.uuid4())
        
        if recommendation:
            metadata = recommendation.get("retrieval_metadata", {})
            ake_conf = metadata.get("confidence_score", "Unknown")
            diversity = len(metadata.get("organizations_used", []))
            r_latency = metadata.get("retrieval_time_ms", 0)
            l_latency = recommendation.get("llm_latency_ms", 0)
            provider = metadata.get("generation_provider", "Unknown")
            rec_json = json.dumps(recommendation)
        else:
            ake_conf = "Unknown"
            diversity = 0
            r_latency = 0
            l_latency = 0
            provider = "Unknown"
            rec_json = None
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO prediction_history
                (id, timestamp, crop, disease, cnn_confidence, ake_confidence, source_diversity, 
                 retrieval_latency_ms, llm_latency_ms, provider, gradcam_path, recommendation_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                record_id, datetime.utcnow().isoformat(), crop, disease, cnn_conf, ake_conf, diversity,
                r_latency, l_latency, provider, gradcam_path, rec_json
            ))
            conn.commit()
            
        return record_id
        
    def get_recent_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM prediction_history ORDER BY timestamp DESC LIMIT ?", (limit,))
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
            
    def get_system_stats(self) -> Dict[str, Any]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*), AVG(retrieval_latency_ms), AVG(llm_latency_ms) FROM prediction_history")
            row = cursor.fetchone()
            
            return {
                "total_predictions": row[0] or 0,
                "avg_retrieval_ms": int(row[1]) if row[1] else 0,
                "avg_llm_ms": int(row[2]) if row[2] else 0
            }
