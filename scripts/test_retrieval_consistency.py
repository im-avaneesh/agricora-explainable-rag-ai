import os
import json
from services.ake.engine import ake_engine

crop = "Cherry_(including_sour)"
disease = "Powdery Mildew"
query = f"Treatment and management of {disease} in {crop}"

print("1. Predicted crop label from CNN:")
print(f"   Crop: {crop}")
print(f"   Disease: {disease}")

retriever = ake_engine.retriever

print("\n2. Metadata filter sent to ChromaDB:")
filter_dict = {"crop": crop}
print(f"   {filter_dict}")

print("\n3/4/5/6. Execution of retrieve:")
result = retriever.retrieve(crop, disease, query, top_k_initial=20, top_k_final=5)
trace = result.get('trace', [])
print(f"   Initial Chunks (Before Filtering): N/A (ChromaDB does filter internally)")
for t in trace:
    print(f"   {t}")
print(f"   Final Evidences: {len(result.get('evidence', []))}")

print("\n7. Complete metadata for retrieved chunks:")
for i, chunk in enumerate(result.get('evidence', [])):
    print(f"Chunk {i+1} Metadata: {chunk.metadata}")

# Let's test the fix manually
print("\n--- Testing with Normalized Crop Name ---")
# We should see if Cherry works
print("\nUsing normalized crop: 'Cherry'")
result_fixed = retriever.retrieve("Cherry", disease, query, top_k_initial=20, top_k_final=5)
trace_fixed = result_fixed.get('trace', [])
for t in trace_fixed:
    print(f"   {t}")
print(f"   Final Evidences: {len(result_fixed.get('evidence', []))}")
