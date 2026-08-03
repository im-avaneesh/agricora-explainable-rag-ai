from services.ake.engine import AgriculturalKnowledgeEngine
engine = AgriculturalKnowledgeEngine()

for crop, disease in [("Apple", "Apple Scab"), ("Potato", "Early Blight")]:
    print(f"\n{'='*50}\nRETRIEVED FOR {crop}\n{'='*50}")
    query = f"Treatment and management of {disease} in {crop}"
    retrieval = engine.retriever.retrieve(crop, disease, query, 20, 5)
    for i, chunk in enumerate(retrieval['evidence']):
        print(f"[{i+1}] Title: {chunk.metadata.title}")
        print(f"    Organization: {chunk.metadata.organization}")
        print(f"    Retrieval Score: {round(chunk.relevance_score, 3)}")
        preview = chunk.text[:150].replace('\n', ' ')
        print(f"    Chunk Preview: {preview}...")
        print()
