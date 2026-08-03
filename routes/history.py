from flask import Blueprint, render_template, current_app
from services.history_tracker import HistoryTracker

history_bp = Blueprint('history', __name__)

@history_bp.route('/history')
def history():
    tracker = HistoryTracker()
    records = tracker.get_recent_history(limit=50)
    
    return render_template('history.html', records=records)
