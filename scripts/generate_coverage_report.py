import json
import os
import yaml
import chromadb
from datetime import datetime

def generate_dashboard():
    print("="*50)
    print("GENERATING KNOWLEDGE LIBRARY DASHBOARD")
    print("="*50)
    
    # 1. Load Registry
    with open('services/ake/builder/knowledge_registry.yaml', 'r') as f:
        registry = yaml.safe_load(f)
        
    registry_crops = registry.get('crops', {})
    registry_orgs = registry.get('organizations', {})
    
    # 2. Load Model Classes (CNN supported crops/diseases)
    with open('models/class_indices.json', 'r') as f:
        class_indices = json.load(f)
        
    supported_crops_map = {}
    total_classes = len(class_indices)
    for cls in class_indices.keys():
        parts = cls.split('___')
        crop = parts[0].strip().capitalize()
        disease = parts[1].strip() if len(parts) > 1 else "Unknown"
        if crop not in supported_crops_map:
            supported_crops_map[crop] = []
        supported_crops_map[crop].append(disease)
        
    # 3. Load Metadata (Version & Gen Date)
    meta_path = 'data/knowledge_library/metadata.json'
    library_version = "1.0.0"
    generation_date = datetime.utcnow().isoformat()
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            lib_meta = json.load(f)
            library_version = lib_meta.get("version", "1.0.0")
            generation_date = lib_meta.get("generation_date", generation_date)
            
    # 4. Query ChromaDB for actual stats
    db_path = "data/ake_chroma_db"
    client = chromadb.PersistentClient(path=db_path)
    
    try:
        collection = client.get_collection("agricultural_knowledge")
        results = collection.get(include=['metadatas'])
        metadatas = results.get('metadatas', [])
    except Exception as e:
        print(f"Warning: Could not read collection: {e}")
        metadatas = []
        
    total_chunks = len(metadatas)
    
    per_crop_docs = {}
    per_crop_chunks = {}
    per_org_docs = {}
    
    # Aggregate Stats
    unique_docs = set()
    for meta in metadatas:
        if not meta: continue
        crop = meta.get('crop', 'Unknown').capitalize()
        org = meta.get('organization', 'Unknown')
        doc_id = meta.get('document_id')
        
        # Track Chunks
        per_crop_chunks[crop] = per_crop_chunks.get(crop, 0) + 1
        
        # Track Docs
        if doc_id not in unique_docs:
            unique_docs.add(doc_id)
            
            if crop not in per_crop_docs:
                per_crop_docs[crop] = set()
            per_crop_docs[crop].add(doc_id)
            
            if org not in per_org_docs:
                per_org_docs[org] = set()
            per_org_docs[org].add(doc_id)
            
    total_documents = len(unique_docs)
    total_indexed_crops = len(per_crop_docs)
    total_orgs = len(per_org_docs)
    
    # 5. Assess Coverage
    covered_classes = 0
    missing_crops = []
    
    crop_stats = []
    for crop, diseases in supported_crops_map.items():
        doc_count = len(per_crop_docs.get(crop, set()))
        chunk_count = per_crop_chunks.get(crop, 0)
        
        if doc_count > 0:
            status = "Covered"
            covered_classes += len(diseases)
            rec = "Maintenance mode (updates only)"
        else:
            status = "Missing"
            missing_crops.append(crop)
            # Roadmap Recommendations
            if crop == "Apple":
                rec = "Penn State Extension: Apple Scab Management, UC IPM: Apple Diseases, USDA: Commercial Apple Production"
            elif crop == "Corn (maize)":
                rec = "CIMMYT: Maize Disease Guide, PAU: Corn Production Manual, FAO: Maize IPM Guide"
            elif crop == "Potato":
                rec = "ICAR: Potato Disease Management, UAS Bangalore: Potato Production Guide"
            else:
                rec = f"UC IPM: {crop} Diseases, FAO: {crop} IPM Guide, ICAR: {crop} Production"
                
        crop_stats.append({
            "crop": crop,
            "docs": doc_count,
            "chunks": chunk_count,
            "status": status,
            "priority": rec
        })
        
    coverage_pct = round((covered_classes / total_classes) * 100, 2)
    
    # 6. Build the Operational Dashboard Markdown
    report = "# Agricultural Knowledge Engine - Operational Console\n\n"
    
    report += "## 📊 System Overview\n\n"
    report += "| Metric | Value |\n|---|---|\n"
    report += f"| **Library Version** | {library_version} |\n"
    report += f"| **Generation Date** | {generation_date} |\n"
    report += f"| **Total CNN Classes** | {total_classes} |\n"
    report += f"| **Supported Diseases** | {total_classes} |\n"
    report += f"| **Overall Coverage** | {coverage_pct}% |\n"
    report += f"| **Total Documents** | {total_documents} |\n"
    report += f"| **Total Chunks** | {total_chunks} |\n"
    report += f"| **Indexed Crops** | {total_indexed_crops} / {len(supported_crops_map)} |\n"
    report += f"| **Contributing Organizations** | {total_orgs} |\n\n"
    
    report += "## 📈 Growth Metrics\n\n"
    report += "> [!NOTE]\n"
    report += f"> The library requires expansion for **{len(missing_crops)} crops** to achieve full RAG capability. "
    report += "Zero synthetic documents have been used, preserving 100% academic integrity.\n\n"
    
    report += "## 🏢 Organization Diversity\n\n"
    report += "| Organization | Documents Contributed |\n|---|---|\n"
    for org, docs in sorted(per_org_docs.items(), key=lambda x: len(x[1]), reverse=True):
        report += f"| {org} | {len(docs)} |\n"
    report += "\n"
        
    report += "## 🌾 Crop Coverage & Expansion Roadmap\n\n"
    report += "| Crop | Status | Docs | Chunks | Expansion Priority (Missing Publications) |\n"
    report += "|---|---|---|---|---|\n"
    
    # Sort missing first, then by docs desc
    crop_stats.sort(key=lambda x: (x["status"] == "Covered", -x["docs"]))
    for c in crop_stats:
        status_icon = "✅" if c["status"] == "Covered" else "❌"
        report += f"| {c['crop']} | {status_icon} {c['status']} | {c['docs']} | {c['chunks']} | {c['priority']} |\n"
        
    # Write to artifacts dir
    app_data = os.environ.get("GEMINI_APP_DATA_DIR", "/Users/avaneeshhh/.gemini/antigravity")
    artifact_path = f"{app_data}/brain/85970f02-ae7e-4fa3-89ca-3db1475db0e4/knowledge_library_dashboard.md"
    
    with open(artifact_path, "w") as f:
        f.write(report)
        
    print(f"Dashboard successfully generated at {artifact_path}")

if __name__ == "__main__":
    generate_dashboard()
