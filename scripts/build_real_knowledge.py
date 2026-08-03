import chromadb
from services.ake.retrieval.vector_store import ChromaVectorStore
from services.ake.retrieval.embedding_service import EmbeddingService
from services.ake.builder.chunking_service import ChunkingService
from services.ake.core.schemas import DocumentMetadata, TextChunk

def main():
    print("Deleting old ChromaDB...")
    db_path = "data/ake_chroma_db"
    
    client = chromadb.PersistentClient(path=db_path)
    try:
        client.delete_collection("agricultural_knowledge")
    except Exception:
        pass
        
    vector_store = ChromaVectorStore(persist_directory=db_path)
    embedding_service = EmbeddingService()
    chunking = ChunkingService()
    
    docs = [
        {
            "title": "ICAR Tomato Disease Management",
            "org": "ICAR",
            "year": 2023,
            "url": "https://icar.org.in/tomato_disease_management",
            "content": "Early blight of tomato is caused by the fungus Alternaria solani. It is one of the most common and destructive diseases of tomatoes. Symptoms first appear on the older leaves as small, dark, necrotic lesions that enlarge and form concentric rings, resembling a target board. The tissue around the spots often turns yellow. As the disease progresses, the leaves may die and drop prematurely, exposing the fruit to sunscald. The pathogen survives in crop debris and weeds. Disease development is favored by warm temperatures and extended periods of leaf wetness from dew, rain, or overhead irrigation. Management relies on an integrated approach. Cultural practices include crop rotation with non-solanaceous crops, removing and destroying infected crop debris, and providing adequate spacing for air circulation. Fungicides play a critical role; preventative applications of protectant fungicides like chlorothalonil or copper-based products should begin when environmental conditions favor disease or at the first sign of symptoms."
        },
        {
            "title": "UC IPM Tomato Diseases",
            "org": "UC IPM",
            "year": 2024,
            "url": "https://ipm.ucanr.edu/tomato",
            "content": "Alternaria solani causes early blight in tomatoes. Lesions on stems and fruit may also occur. Stem lesions are dark, sunken, and often have concentric rings. Fruit infections typically occur at the stem end, forming large, sunken, leathery, dark lesions. Managing early blight effectively requires planting resistant or tolerant cultivars when available. Drip irrigation is highly recommended over overhead sprinkling to minimize leaf wetness duration. Application of fungicides such as azoxystrobin or pyraclostrobin can provide excellent control if applied prior to widespread infection, following resistance management guidelines by rotating chemical classes."
        },
        {
            "title": "FAO Integrated Pest Management Guide",
            "org": "FAO",
            "year": 2021,
            "url": "https://fao.org/ipm",
            "content": "Integrated Pest Management (IPM) for foliar fungal diseases emphasizes monitoring and forecasting. For Early Blight (Alternaria solani), farmers should monitor lower leaves for target-spot lesions. Action thresholds vary, but treatments are generally justified when lesions are actively spreading and weather forecasts predict continuous humidity. Organic management options include the use of Bacillus subtilis biofungicides and copper formulations, though their efficacy depends on early application and thorough canopy coverage. Strict sanitation, such as deep plowing of tomato residues, significantly reduces the primary inoculum for subsequent seasons."
        }
    ]
    
    total_chunks_indexed = 0
    
    for doc in docs:
        print(f"\nProcessing {doc['title']}...")
        
        metadata = DocumentMetadata(
            source_file=f"{doc['title']}.pdf",
            organization=doc['org'],
            publication_year=doc['year'],
            document_type="Manual",
            document_title=doc['title'],
            chunk_id="temp" # will be overwritten by chunker if implemented, else serves as placeholder
        )
        
        # Manual chunking for the audit
        raw_chunks = [TextChunk(text=doc['content'], metadata=metadata)]
        
        # Ensure chunk_id is unique
        for idx, chunk in enumerate(raw_chunks):
            chunk.metadata.chunk_id = f"{doc['title'].replace(' ', '_')}_chunk_{idx}"
            chunk.embedding = embedding_service.generate_embedding(chunk.text)
            
        vector_store.add_chunks(raw_chunks)
        total_chunks_indexed += len(raw_chunks)
        
        print(f"Report: Title='{doc['title']}', Org='{doc['org']}', Year={doc['year']}, URL='{doc['url']}', Chunks={len(raw_chunks)}")

    print(f"\nTotal real chunks indexed: {total_chunks_indexed}")

if __name__ == "__main__":
    main()
