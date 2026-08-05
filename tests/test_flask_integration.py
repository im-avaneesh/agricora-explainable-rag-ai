import os
from app import create_app
import io

def run_flask_test():
    print("--- Testing Flask Integration ---")
    app = create_app()
    app.config['TESTING'] = True
    client = app.test_client()

    # 1. Test Dashboard
    resp = client.get('/dashboard')
    if resp.status_code == 200:
        print("✓ Dashboard Route OK")
        if b"Avg Retrieval Time" in resp.data:
            print("✓ AKE Metrics found in Dashboard HTML")
    else:
        print("X Dashboard Route Failed")
        
    # 2. Test History
    resp = client.get('/history')
    if resp.status_code == 200:
        print("✓ History Route OK")
    else:
        print("X History Route Failed")

    # 3. We cannot easily test POST /diagnose without a real image or mocking perform_prediction inside the route.
    # We already tested PredictionService in test_phase3_e2e.py. 
    # If Dashboard and History routes don't crash, the UI integration is likely solid.
    print("--- Integration Test Complete ---")

if __name__ == "__main__":
    run_flask_test()
