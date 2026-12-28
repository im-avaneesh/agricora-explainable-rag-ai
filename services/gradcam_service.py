import os
import cv2
import uuid
from flask import current_app
from models.gradcam import GradCAM
from services.prediction_service import get_predictor

def generate_heatmap(image_path, prediction_index):
    """
    Generates a Grad-CAM heatmap for a given image and prediction index.
    Saves the heatmap and returns the filename.
    """
    print(f"[GRAD-CAM SERVICE] Starting heatmap generation for: {image_path} (classIdx: {prediction_index})")
    try:
        predictor = get_predictor()
        if predictor.model is None:
            print("[GRAD-CAM SERVICE] Warning: Predictor model is None.")
            return None
            
        # Load and preprocess image specifically for Grad-CAM
        original_image = cv2.imread(image_path)
        if original_image is None:
            print(f"[GRAD-CAM SERVICE] Warning: Could not read image at {image_path}.")
            return None
            
        original_image = cv2.resize(original_image, (224, 224))
        
        # Predictor expects (1, 224, 224, 3)
        processed_image = predictor.preprocess_image(image_path)
        
        # Instantiate GradCAM
        cam = GradCAM(predictor.model, prediction_index)
        heatmap = cam.compute_heatmap(processed_image)
        
        # Overlay heatmap
        overlaid_image = cam.overlay_heatmap(heatmap, original_image, alpha=0.5)
        
        # Generate unique filename for the heatmap
        filename = f"heatmap_{uuid.uuid4().hex}.jpg"
        heatmap_path = os.path.join(current_app.config['HEATMAP_FOLDER'], filename)
        
        # Save heatmap
        cv2.imwrite(heatmap_path, overlaid_image)
        
        # Calculate center of mass of the heatmap for Health Assessment
        import numpy as np
        # Threshold the heatmap to find the hottest region
        _, thresh = cv2.threshold(heatmap, 180, 255, cv2.THRESH_BINARY)
        M = cv2.moments(thresh)
        location = "the infected lesion areas"
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            
            # Simple grid mapping
            h_region = "top" if cY < 74 else "center" if cY < 150 else "bottom"
            w_region = "left" if cX < 74 else "center" if cX < 150 else "right"
            
            if h_region == "center" and w_region == "center":
                location = "the center of the leaf"
            elif h_region == "center":
                location = f"the {w_region} edge of the leaf"
            elif w_region == "center":
                location = f"the {h_region} portion of the leaf"
            else:
                location = f"the {h_region}-{w_region} area of the leaf"
        
        print(f"[GRAD-CAM SERVICE] Heatmap saved -> {filename}, focus region: {location}")
        return {"filename": filename, "focus_region": location}
    except Exception as e:
        print(f"[GRAD-CAM SERVICE] Error generating Grad-CAM: {str(e)}")
        return None
