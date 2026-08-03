import sqlite3
import json
from datetime import datetime, timedelta
from flask import current_app
from services.recommendation.config import CACHE_DURATION_HOURS

def get_cached_recommendation(crop: str, disease: str) -> dict:
    """
    Checks the SQLite cache for a recent valid recommendation.
    Key: Crop, Disease.
    """
    try:
        conn = sqlite3.connect(current_app.config['DATABASE_PATH'])
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        # Check for unexpired cache
        expiry_threshold = datetime.now() - timedelta(hours=CACHE_DURATION_HOURS)
        cursor.execute(
            "SELECT * FROM recommendation_cache WHERE crop = ? AND disease = ? AND retrieval_timestamp > ? ORDER BY retrieval_timestamp DESC LIMIT 1",
            (crop, disease, expiry_threshold)
        )
        row = cursor.fetchone()
        
        if row:
            payload = json.loads(row['payload_json'])
            # Attach cache metadata
            payload['reliability'] = {
                "badge": "🟡 Cached Recommendation",
                "timestamp": row['retrieval_timestamp'],
                "method": f"Cached ({row['source']})"
            }
            return payload
            
    except Exception as e:
        print(f"[Cache Error] Read failed: {e}")
    finally:
        if 'conn' in locals():
            conn.close()
            
    return None

def save_to_cache(crop: str, disease: str, sources_used: int, payload: dict):
    """
    Saves a successful live retrieval to the cache.
    """
    try:
        conn = sqlite3.connect(current_app.config['DATABASE_PATH'])
        cursor = conn.cursor()
        
        source_key = f"Multiple Trusted Sources ({sources_used})" if sources_used > 1 else "Single Trusted Source"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        cursor.execute(
            "INSERT INTO recommendation_cache (crop, disease, source, retrieval_timestamp, payload_json) VALUES (?, ?, ?, ?, ?)",
            (crop, disease, source_key, timestamp, json.dumps(payload))
        )
        conn.commit()
    except Exception as e:
        print(f"[Cache Error] Write failed: {e}")
    finally:
        if 'conn' in locals():
            conn.close()
