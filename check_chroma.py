import chromadb
from pprint import pprint

client = chromadb.PersistentClient(path="data/ake_chroma_db")
collection = client.get_collection("agricultural_knowledge")

results = collection.get(include=['documents', 'metadatas'])
print("Total chunks:", len(results['ids']))

if len(results['ids']) > 0:
    for i in range(min(3, len(results['ids']))):
        print("\n--- CHUNK", i, "---")
        print("ID:", results['ids'][i])
        print("Metadata:", results['metadatas'][i])
        print("Document:", results['documents'][i][:200] + "...")
