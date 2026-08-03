from services.ake.retrieval.vector_store import ChromaVectorStore
vs = ChromaVectorStore('data/ake_chroma_db')
results1 = vs.collection.get(where={'crop': 'Cherry'})
print(f"Docs with Cherry: {len(results1['ids'])}")
results2 = vs.collection.get(where={'crop': 'Cherry_(including_sour)'})
print(f"Docs with Cherry_(including_sour): {len(results2['ids'])}")
results_all = vs.collection.get()
crops = set([m.get('crop') for m in results_all['metadatas']])
print(f"All crops in DB: {crops}")
