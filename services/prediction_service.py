from models.predictor import CropPredictor
from flask import current_app
import os

# Global instance to avoid reloading model on every request
_predictor_instance = None
from services.ake.engine import ake_engine
from services.history_tracker import HistoryTracker

def get_predictor():
    global _predictor_instance
    if _predictor_instance is None:
        model_path = current_app.config['MODEL_PATH']
        class_indices_path = current_app.config['CLASS_INDICES_PATH']
        _predictor_instance = CropPredictor(model_path=model_path, class_indices_path=class_indices_path)
        _predictor_instance.load_resources()
    return _predictor_instance

import cv2
import numpy as np

def assess_image_quality(image_path):
    """
    Evaluates image quality using OpenCV.
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return {"status": "Poor", "details": "Could not read image"}
            
        h, w = img.shape[:2]
        resolution = f"{w}x{h}"
        orientation = "Landscape" if w > h else "Portrait" if h > w else "Square"
        
        # Brightness and contrast
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)
        contrast = np.std(gray)
        
        brightness_status = "Good"
        if brightness < 40: brightness_status = "Too Dark"
        elif brightness > 220: brightness_status = "Too Bright"
            
        # Blur detection (Variance of Laplacian)
        blur_val = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_status = "Low" if blur_val > 100 else "High (Blurry)"
        
        # Leaf Coverage (Excess Green Index approximation)
        # ExG = 2G - R - B
        b, g, r = cv2.split(img.astype(float))
        exg = 2*g - r - b
        green_mask = exg > 30
        coverage_pct = int((np.sum(green_mask) / (w * h)) * 100)
        
        # Multiple leaf detection using contours
        mask_uint8 = (green_mask * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        large_contours = [c for c in contours if cv2.contourArea(c) > (w * h * 0.05)]
        multiple_leaves = len(large_contours) > 1
        
        status = "Excellent"
        if blur_val <= 100 or brightness_status != "Good" or coverage_pct < 10:
            status = "Poor"
        elif coverage_pct < 30 or multiple_leaves:
            status = "Fair"
            
        print(f"[QUALITY] Image assessment completed -> Status: {status}, Resolution: {resolution}, Brightness: {brightness_status}, Blur: {blur_status}, Coverage: {coverage_pct}%")
        return {
            "status": status,
            "resolution": resolution,
            "orientation": orientation,
            "brightness": brightness_status,
            "contrast": f"{contrast:.1f}",
            "blur": blur_status,
            "coverage": f"{coverage_pct}%",
            "multiple_leaves": multiple_leaves
        }
    except Exception as e:
        print(f"Error in image quality assessment: {e}")
        return {"status": "Unknown", "details": str(e)}

def perform_prediction(image_path):
    """
    Service layer bridging the routes and the ML model.
    Handles error trapping and formats the output.
    """
    try:
        predictor = get_predictor()
        top_3 = predictor.predict(image_path)
        
        # Image quality assessment
        quality = assess_image_quality(image_path)
        
        # The primary prediction is the first item in top_3
        primary_prediction = top_3[0]
        
        # Get numerical index of primary prediction
        pred_idx = predictor.class_indices[primary_prediction['class_name']]
        
        # Parse crop and disease
        pred_parts = primary_prediction['class_name'].split('___')
        crop = pred_parts[0]
        disease = pred_parts[1].replace('_', ' ') if len(pred_parts) > 1 else 'Unknown'
        
        return {
            "success": True,
            "prediction_raw": primary_prediction['class_name'],
            "crop": crop,
            "disease": disease,
            "confidence": primary_prediction['confidence'],
            "top_3": top_3,
            "prediction_index": pred_idx,
            "image_quality": quality,
            "error": None
        }
    except FileNotFoundError as e:
        return {
            "success": False,
            "error": str(e)
        }
    except Exception as e:
        return {
            "success": False,
            "error": f"An unexpected error occurred during prediction: {str(e)}"
        }

def predict_and_recommend(image_path: str):
    """
    Service-Oriented Architecture Entry Point.
    Executes CNN -> Quality Assessment -> RAG Engine -> Cache -> History.
    """
    print(f"[PREDICT_AND_RECOMMEND] Starting pipeline for: {image_path}")
    pred_result = perform_prediction(image_path)
    if not pred_result.get("success"):
        print(f"[PREDICT_AND_RECOMMEND] Prediction failed: {pred_result.get('error')}")
        return {"prediction": pred_result, "recommendation": None, "history_id": None}
        
    crop = pred_result['crop']
    disease = pred_result['disease']
    cnn_conf = pred_result['confidence']
    
    if disease.lower() == 'healthy':
        print(f"[PREDICT_AND_RECOMMEND] Leaf is healthy ({crop}). Skipping treatment recommendation.")
        recommendation = None
    else:
        print(f"[PREDICT_AND_RECOMMEND] Querying AKE RAG Engine for {crop} / {disease}...")
        recommendation = ake_engine.get_recommendation(crop, disease)
        print(f"[PREDICT_AND_RECOMMEND] AKE RAG completed (cached={recommendation.get('cached', False) if recommendation else False}).")
    
    history = HistoryTracker()    
    history_id = history.record_prediction(
        crop=crop,
        disease=disease,
        cnn_conf=cnn_conf,
        recommendation=recommendation,
        gradcam_path="" # GradCAM generated elsewhere or updated later
    )
    print(f"[PREDICT_AND_RECOMMEND] Saved diagnosis record to History DB (ID: {history_id})")
    
    return {
        "prediction": pred_result,
        "recommendation": recommendation,
        "history_id": history_id
    }
