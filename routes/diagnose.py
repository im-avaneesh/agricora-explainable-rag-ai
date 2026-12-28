import os
import uuid
import json
from flask import Blueprint, render_template, request, current_app, redirect, url_for, flash
from werkzeug.utils import secure_filename
from services.prediction_service import predict_and_recommend
from services.gradcam_service import generate_heatmap

diagnose_bp = Blueprint('diagnose', __name__)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in current_app.config['ALLOWED_EXTENSIONS']

def load_disease_info(class_name):
    info_path = os.path.join(current_app.config['BASE_DIR'], 'data', 'disease_info.json')
    if os.path.exists(info_path):
        with open(info_path, 'r') as f:
            data = json.load(f)
            return data.get(class_name, None)
    return None

@diagnose_bp.route('/diagnose', methods=['GET', 'POST'])
def diagnose():
    if request.method == 'POST':
        if 'image' not in request.files:
            flash('No file part', 'danger')
            return redirect(request.url)
            
        file = request.files['image']
        
        if file.filename == '':
            flash('No selected file', 'danger')
            return redirect(request.url)
            
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4().hex}_{filename}"
            filepath = os.path.join(current_app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(filepath)
            print(f"[ROUTE /diagnose] Upload saved to: {filepath}")
            
            # Predict and Recommend via SOA
            print(f"[ROUTE /diagnose] Stage 1: Initiating predict_and_recommend...")
            result_payload = predict_and_recommend(filepath)
            
            result = result_payload.get('prediction', {})
            if not result or not result.get('success'):
                print(f"[ROUTE /diagnose] Prediction failed: {result.get('error')}")
                flash(result.get('error', 'Prediction failed'), 'danger')
                return redirect(request.url)
                
            # GradCAM
            print(f"[ROUTE /diagnose] Stage 2: Initiating Grad-CAM for classIdx={result['prediction_index']}...")
            heatmap_data = generate_heatmap(filepath, result['prediction_index'])
            heatmap_filename = heatmap_data['filename'] if heatmap_data else None
            focus_region = heatmap_data['focus_region'] if heatmap_data else "the leaf"
            print(f"[ROUTE /diagnose] Grad-CAM completed -> Heatmap file: {heatmap_filename}")
            
            recommendation = result_payload.get('recommendation')
            history_id = result_payload.get('history_id')
            
            # AI Health Assessment Generation (kept for backward compatibility or UI context)
            q_status = result['image_quality']['status']
            q_phrase = "increases prediction reliability" if q_status in ["Excellent", "Good"] else "may reduce prediction reliability"
            
            disease_name = result['disease']
            if disease_name.lower() == 'healthy':
                assessment_first_sentence = "The uploaded leaf appears to be healthy."
            else:
                assessment_first_sentence = f"The uploaded leaf shows symptoms consistent with {disease_name}."
                
            health_assessment = (
                f"{assessment_first_sentence} "
                f"Image quality is {q_status.lower()}, which {q_phrase}. "
                f"Grad-CAM indicates the model focused primarily on {focus_region}. "
            )
            
            # Note: We skip saving to the old database_service because HistoryTracker handles it.
            
            # Hotfix: Update HistoryTracker with the original uploaded image so the History page can display it.
            # We do this here to avoid modifying backend logic in services/prediction_service.py
            if history_id:
                import sqlite3
                db_path = os.path.join(current_app.config['BASE_DIR'], 'data', 'history.db')
                try:
                    with sqlite3.connect(db_path) as conn:
                        conn.execute("UPDATE prediction_history SET gradcam_path = ? WHERE id = ?", (unique_filename, history_id))
                except Exception:
                    pass
            
            print(f"[ROUTE /diagnose] Stage 3: Rendering result.html for {result['crop']} - {result['disease']}")
            return render_template(
                'result.html',
                uploaded_image=unique_filename,
                heatmap_image=heatmap_filename,
                prediction_raw=result['prediction_raw'],
                crop=result['crop'],
                disease=result['disease'],
                confidence=result['confidence'],
                top_3=result['top_3'],
                image_quality=result['image_quality'],
                health_assessment=health_assessment,
                recommendation=recommendation,
                history_id=history_id
            )
        else:
            flash('Allowed file types are png, jpg, jpeg', 'warning')
            return redirect(request.url)
            
    return render_template('diagnose.html')
