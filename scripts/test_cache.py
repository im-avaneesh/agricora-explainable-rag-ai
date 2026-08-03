import timeit
import os
from services.ake.engine import ake_engine

# Make sure we're in the right cwd
os.chdir('/Users/avaneeshhh/project-crop_disease_detection')

crop = "Apple"
disease = "Apple Black Rot"

print("--- Request 1 (Should Miss) ---")
start = timeit.default_timer()
res1 = ake_engine.get_recommendation(crop, disease)
print(f"Time: {timeit.default_timer() - start:.2f}s | Cached: {res1.get('cached')}")

print("--- Request 2 (Should Hit) ---")
start = timeit.default_timer()
res2 = ake_engine.get_recommendation(crop, disease)
print(f"Time: {timeit.default_timer() - start:.2f}s | Cached: {res2.get('cached')}")
