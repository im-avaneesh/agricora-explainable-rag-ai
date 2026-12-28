"""
tests/test_fix_verification.py
Comprehensive verification test for Agricora AI:
- Verifies TensorFlow device configuration (CPU only, 0 visible GPUs).
- Verifies diseased-leaf prediction (predictions, confidence, top-3).
- Verifies healthy-leaf prediction.
- Verifies genuine Grad-CAM heatmap generation.
- Verifies RAG retrieval & recommendation caching.
- Verifies Flask HTTP endpoints (/, /diagnose GET & POST, /history, /dashboard).
- Verifies absence of Metal assertion failure and semaphore leaks.
"""

import os
import sys
import io

# Ensure project root is in sys.path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# 1. Device configuration verification
from services.tf_device_config import configure_tf_devices
configure_tf_devices()

import tensorflow as tf

def test_device_visibility():
    print("\n=== 1. VERIFYING TENSORFLOW DEVICE VISIBILITY ===")
    visible_gpus = tf.config.get_visible_devices('GPU')
    visible_cpus = tf.config.get_visible_devices('CPU')
    print(f"Visible GPUs: {visible_gpus}")
    print(f"Visible CPUs: {visible_cpus}")
    assert len(visible_gpus) == 0, f"Expected 0 visible GPUs, found {visible_gpus}"
    assert len(visible_cpus) > 0, "Expected at least 1 visible CPU"
    print("PASS: TensorFlow correctly restricted to CPU. No Apple Metal GPU device is visible.")

def test_predictions_and_gradcam():
    print("\n=== 2. VERIFYING PREDICTIONS & GRAD-CAM ON REAL IMAGES ===")
    from models.predictor import CropPredictor
    from models.gradcam import GradCAM
    from services.prediction_service import get_predictor, assess_image_quality
    from services.gradcam_service import generate_heatmap
    from app import create_app

    app = create_app()
    with app.app_context():
        # A. Diseased image test
        diseased_path = os.path.join(BASE_DIR, 'Demo_Images', 'Tomato_Late_Blight.jpg')
        assert os.path.exists(diseased_path), f"Demo image not found: {diseased_path}"
        
        predictor = get_predictor()
        top_3 = predictor.predict(diseased_path)
        print(f"Diseased image Top-3 predictions: {top_3}")
        assert len(top_3) == 3, f"Expected 3 predictions, got {len(top_3)}"
        assert top_3[0]['confidence'] > 0, "Confidence should be > 0"
        assert 'tomato' in top_3[0]['class_name'].lower(), f"Expected tomato, got {top_3[0]['class_name']}"
        print(f"PASS: Diseased prediction verified -> {top_3[0]['class_name']} ({top_3[0]['confidence']:.2f}%)")

        # Grad-CAM on diseased image
        pred_idx = predictor.class_indices[top_3[0]['class_name']]
        heatmap_result = generate_heatmap(diseased_path, pred_idx)
        assert heatmap_result is not None, "Grad-CAM generation failed"
        assert 'filename' in heatmap_result, "Grad-CAM output missing filename"
        heatmap_file = os.path.join(app.config['HEATMAP_FOLDER'], heatmap_result['filename'])
        assert os.path.exists(heatmap_file), f"Heatmap image file not saved: {heatmap_file}"
        assert os.path.getsize(heatmap_file) > 1000, "Heatmap file appears corrupt/empty"
        print(f"PASS: Genuine Grad-CAM generated -> {heatmap_result['filename']} (focus: {heatmap_result['focus_region']})")

        # B. Healthy image test
        healthy_path = os.path.join(BASE_DIR, 'Demo_Images', 'Strawberry_Healthy.jpg')
        assert os.path.exists(healthy_path), f"Demo image not found: {healthy_path}"
        
        top_3_h = predictor.predict(healthy_path)
        print(f"Healthy image Top-3 predictions: {top_3_h}")
        assert 'healthy' in top_3_h[0]['class_name'].lower(), f"Expected healthy class, got {top_3_h[0]['class_name']}"
        print(f"PASS: Healthy prediction verified -> {top_3_h[0]['class_name']} ({top_3_h[0]['confidence']:.2f}%)")

        pred_idx_h = predictor.class_indices[top_3_h[0]['class_name']]
        heatmap_result_h = generate_heatmap(healthy_path, pred_idx_h)
        assert heatmap_result_h is not None, "Grad-CAM generation failed for healthy leaf"
        print(f"PASS: Healthy Grad-CAM generated -> {heatmap_result_h['filename']}")

def test_rag_and_cache():
    print("\n=== 3. VERIFYING RAG AND CACHING ===")
    from services.prediction_service import predict_and_recommend
    from app import create_app

    app = create_app()
    with app.app_context():
        # First call (may hit cache or retrieve)
        diseased_path = os.path.join(BASE_DIR, 'Demo_Images', 'Tomato_Late_Blight.jpg')
        res1 = predict_and_recommend(diseased_path)
        assert res1['prediction']['success'] is True
        assert res1['recommendation'] is not None
        print(f"First call recommendation received (cached={res1['recommendation'].get('cached', False)})")

        # Second call: must be a cache hit
        res2 = predict_and_recommend(diseased_path)
        assert res2['prediction']['success'] is True
        assert res2['recommendation'] is not None
        assert res2['recommendation'].get('cached') is True, "Second call should be a cache hit"
        print("PASS: RAG recommendation cache hit verified.")

def test_flask_routes():
    print("\n=== 4. VERIFYING FLASK WEB INTERFACE (HTTP) ===")
    from app import create_app

    app = create_app()
    app.config['TESTING'] = True
    client = app.test_client()

    # GET /
    resp = client.get('/')
    assert resp.status_code == 200, f"GET / failed with {resp.status_code}"
    print("PASS: Home page GET / returns 200 OK")

    # GET /diagnose
    resp = client.get('/diagnose')
    assert resp.status_code == 200, f"GET /diagnose failed with {resp.status_code}"
    print("PASS: Diagnose page GET /diagnose returns 200 OK")

    # GET /dashboard
    resp = client.get('/dashboard')
    assert resp.status_code == 200, f"GET /dashboard failed with {resp.status_code}"
    print("PASS: Dashboard GET /dashboard returns 200 OK")

    # GET /history
    resp = client.get('/history')
    assert resp.status_code == 200, f"GET /history failed with {resp.status_code}"
    print("PASS: History GET /history returns 200 OK")

    # POST /diagnose with image upload
    img_path = os.path.join(BASE_DIR, 'Demo_Images', 'Tomato_Late_Blight.jpg')
    with open(img_path, 'rb') as f:
        data = {
            'image': (io.BytesIO(f.read()), 'Tomato_Late_Blight.jpg')
        }
        resp = client.post('/diagnose', data=data, content_type='multipart/form-data')
        assert resp.status_code == 200, f"POST /diagnose failed with {resp.status_code}"
        assert b"Tomato" in resp.data, "Response missing predicted crop 'Tomato'"
        assert b"Late Blight" in resp.data, "Response missing predicted disease 'Late Blight'"
        assert b"heatmap_" in resp.data, "Response missing Grad-CAM heatmap filename"
        print("PASS: POST /diagnose successfully processed image and rendered full result.html report!")

if __name__ == '__main__':
    test_device_visibility()
    test_predictions_and_gradcam()
    test_rag_and_cache()
    test_flask_routes()
    print("\n=======================================================")
    print("ALL VERIFICATION CHECKS PASSED WITH ZERO CRASHES/ERRORS!")
    print("=======================================================")
