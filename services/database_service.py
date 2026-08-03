import sqlite3
import os
from flask import current_app

def get_db_connection():
    conn = sqlite3.connect(current_app.config['DATABASE_PATH'])
    conn.row_factory = sqlite3.Row
    return conn

def init_db(app):
    """Initialize the SQLite database with the required tables if they don't exist."""
    db_path = app.config['DATABASE_PATH']
    
    # Establish connection using context manager safely within app context or outside
    with app.app_context():
        # Ensure the directory exists
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        conn = sqlite3.connect(db_path)
        try:
            cursor = conn.cursor()
            
            # Create predictions table if it doesn't exist
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                crop TEXT NOT NULL,
                disease TEXT NOT NULL,
                confidence REAL NOT NULL,
                image_path TEXT NOT NULL,
                heatmap_path TEXT
            )
            """)
            
            # Safely add new columns to predictions table if they don't exist
            try:
                cursor.execute("ALTER TABLE predictions ADD COLUMN recommendation_source TEXT DEFAULT 'Local Knowledge Base'")
            except sqlite3.OperationalError:
                pass # Column already exists
                
            try:
                cursor.execute("ALTER TABLE predictions ADD COLUMN retrieval_timestamp DATETIME")
            except sqlite3.OperationalError:
                pass # Column already exists

            # Create recommendation_cache table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS recommendation_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                crop TEXT NOT NULL,
                disease TEXT NOT NULL,
                source TEXT NOT NULL,
                retrieval_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                payload_json TEXT NOT NULL
            )
            """)
            
            conn.commit()
        finally:
            conn.close()
