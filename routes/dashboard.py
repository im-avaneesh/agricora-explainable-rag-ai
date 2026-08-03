from flask import Blueprint, render_template, current_app
from services.history_tracker import HistoryTracker
import sqlite3

dashboard_bp = Blueprint('dashboard', __name__)

@dashboard_bp.route('/dashboard')
def dashboard():
    tracker = HistoryTracker()
    
    with sqlite3.connect(tracker.db_path) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        # Total Predictions
        cursor.execute("SELECT COUNT(*) as count FROM prediction_history")
        total_predictions = cursor.fetchone()['count']
        
        # Healthy vs Diseased ratio
        cursor.execute("SELECT COUNT(*) as count FROM prediction_history WHERE LOWER(disease) = 'healthy'")
        healthy_count = cursor.fetchone()['count']
        diseased_count = total_predictions - healthy_count
        
        # Average Confidence (CNN)
        cursor.execute("SELECT AVG(cnn_confidence) as avg_conf FROM prediction_history")
        avg_conf_row = cursor.fetchone()['avg_conf']
        avg_confidence = round(avg_conf_row, 2) if avg_conf_row else 0.0
        
        # Average Latencies
        cursor.execute("SELECT AVG(retrieval_latency_ms) as ret, AVG(llm_latency_ms) as llm FROM prediction_history")
        latencies = cursor.fetchone()
        avg_ret = round(latencies['ret'], 0) if latencies['ret'] else 0
        avg_llm = round(latencies['llm'], 0) if latencies['llm'] else 0
        
        # Top Crops
        cursor.execute("SELECT crop, COUNT(*) as count FROM prediction_history GROUP BY crop ORDER BY count DESC LIMIT 5")
        top_crops = [dict(row) for row in cursor.fetchall()]
        
        # Top Diseases (excluding Healthy)
        cursor.execute("SELECT disease, COUNT(*) as count FROM prediction_history WHERE LOWER(disease) != 'healthy' GROUP BY disease ORDER BY count DESC LIMIT 5")
        top_diseases = [dict(row) for row in cursor.fetchall()]
        
    return render_template('dashboard.html', 
                           total=total_predictions,
                           healthy=healthy_count,
                           diseased=diseased_count,
                           avg_confidence=avg_confidence,
                           avg_retrieval=avg_ret,
                           avg_llm=avg_llm,
                           top_crops=top_crops,
                           top_diseases=top_diseases)
