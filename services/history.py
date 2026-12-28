"""SQLite storage for past diagnoses and cached advice. Reads the schema of older versions."""
import json
import os
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone

_SCHEMA = """
CREATE TABLE IF NOT EXISTS prediction_history (
    id TEXT PRIMARY KEY, timestamp TEXT, crop TEXT, disease TEXT, cnn_confidence REAL, ake_confidence TEXT,
    source_diversity INTEGER, retrieval_latency_ms INTEGER, llm_latency_ms INTEGER, provider TEXT,
    gradcam_path TEXT, recommendation_json TEXT);
CREATE TABLE IF NOT EXISTS recommendation_cache (
    cache_key TEXT PRIMARY KEY, crop TEXT, disease TEXT, kb_version TEXT, timestamp TEXT, recommendation_json TEXT);
"""
UNCERTAIN = "Uncertain"


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()


class History:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)

    def _connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def _all(self, sql, args=()):
        with closing(self._connect()) as db:
            return [dict(row) for row in db.execute(sql, args)]

    def get_cached(self, key):
        rows = self._all("SELECT recommendation_json FROM recommendation_cache WHERE cache_key = ?", (key,))
        return json.loads(rows[0]["recommendation_json"]) if rows else None

    def set_cached(self, key, crop, disease, version, result):
        with closing(self._connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO recommendation_cache VALUES (?, ?, ?, ?, ?, ?)",
                       (key, crop, disease, version, _now(), json.dumps(result)))

    def record(self, crop, disease, confidence, image, advice=None):
        """confidence is 0-1. It is stored as a percentage, as older rows were. image is an upload file name."""
        meta = advice["meta"] if advice else {}
        with closing(self._connect()) as db, db:
            db.execute("INSERT INTO prediction_history VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
                str(uuid.uuid4()), _now(), crop, disease, confidence * 100, None, len(meta.get("publishers", [])),
                meta.get("retrieval_ms"), meta.get("llm_ms") or None, meta.get("provider"), image,
                json.dumps(advice) if advice else None))

    def recent(self, limit=50):
        return self._all("SELECT * FROM prediction_history ORDER BY timestamp DESC LIMIT ?", (limit,))

    def stats(self):
        totals = self._all("""
            SELECT COUNT(*) total, COALESCE(SUM(LOWER(disease) = 'healthy'), 0) healthy,
                   COALESCE(SUM(disease = 'Uncertain'), 0) uncertain, AVG(cnn_confidence) confidence,
                   AVG(NULLIF(retrieval_latency_ms, 0)) retrieval_ms, AVG(NULLIF(llm_latency_ms, 0)) llm_ms
            FROM prediction_history""")[0]
        totals["diseased"] = totals["total"] - totals["healthy"] - totals["uncertain"]
        totals["top_diseases"] = self._all("""
            SELECT disease, COUNT(*) count FROM prediction_history
            WHERE LOWER(disease) NOT IN ('healthy', 'uncertain') GROUP BY disease ORDER BY count DESC, disease LIMIT 5""")
        return totals
