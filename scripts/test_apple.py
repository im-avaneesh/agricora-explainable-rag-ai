from services.ake.engine import AgriculturalKnowledgeEngine
engine = AgriculturalKnowledgeEngine()
retrieval = engine.retriever.retrieve("Apple", "Apple Scab", "Treatment and management of Apple Scab in Apple", 20, 5)
for i, chunk in enumerate(retrieval['evidence']):
    print(f"Chunk {i}: Org={chunk.metadata.organization}, Title={chunk.metadata.title}, Crop={chunk.metadata.crop}")
    print(chunk.text[:200])
