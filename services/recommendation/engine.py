from datetime import datetime
import json
import os
from flask import current_app

from services.recommendation.discovery_service import discover_pages
from services.recommendation.extraction_service import extract_content
from services.recommendation.synthesis_service import synthesize_recommendations
from services.recommendation.cache_service import get_cached_recommendation, save_to_cache

_LOCAL_KB = None

def get_local_kb():
    global _LOCAL_KB
    if _LOCAL_KB is None:
        kb_path = os.path.join(current_app.config['BASE_DIR'], 'data', 'disease_info.json')
        try:
            with open(kb_path, 'r') as f:
                _LOCAL_KB = json.load(f)
        except Exception as e:
            print(f"Error loading local KB: {e}")
            _LOCAL_KB = {}
    return _LOCAL_KB

def get_recommendations(crop: str, disease: str) -> dict:
    """
    Main orchestrator for Trusted Agricultural Knowledge Retrieval.
    Ensures network resilience and offline fallback.
    """
    disease_key = f"{crop}___{disease}"
    
    # 1. Check Cache
    cached = get_cached_recommendation(crop, disease)
    if cached:
        return cached

    # Base fallback payload
    local_kb = get_local_kb().get(disease_key, {})
    base_payload = {
        "description": local_kb.get("description", "No description available."),
        "symptoms": local_kb.get("symptoms", "No symptoms available."),
        "causes": local_kb.get("causes", "No causes available."),
        "organic_treatment": local_kb.get("organic_treatment", "No organic treatment available."),
        "chemical_treatment": local_kb.get("chemical_treatment", "No chemical treatment available."),
        "prevention": local_kb.get("prevention", "No prevention methods available."),
        "ipm": "Implement standard integrated pest management protocols focusing on disease monitoring."
    }

    try:
        # 2. Page Discovery
        discovered_urls = discover_pages(crop, disease)
        
        # 3. Content Extraction
        extracted_pages = []
        verified_references = []
        for d_info in discovered_urls:
            page_data = extract_content(d_info['url'])
            if page_data:
                extracted_pages.append(page_data)
                verified_references.append({
                    "website_name": d_info['type'].split(' ', 1)[-1],
                    "resource_title": page_data['title'],
                    "summary": f"Retrieved management protocol for {crop} {disease}.",
                    "link": page_data['url']
                })
                
        # 4. Multi-Source Synthesis
        if extracted_pages:
            synthesized = synthesize_recommendations(extracted_pages)
            
            # Merge synthesized live data with base offline data
            payload = {
                "description": synthesized['description'] if len(synthesized['description']) > 30 else base_payload['description'],
                "symptoms": synthesized['symptoms'] if len(synthesized['symptoms']) > 30 else base_payload['symptoms'],
                "causes": synthesized['causes'] if len(synthesized['causes']) > 30 else base_payload['causes'],
                "organic_treatment": synthesized['organic_treatment'] if len(synthesized['organic_treatment']) > 30 else base_payload['organic_treatment'],
                "chemical_treatment": synthesized['chemical_treatment'] if len(synthesized['chemical_treatment']) > 30 else base_payload['chemical_treatment'],
                "prevention": synthesized['prevention'] if len(synthesized['prevention']) > 30 else base_payload['prevention'],
                "ipm": synthesized.get('ipm', base_payload['ipm']),
                "advisory": synthesized['advisory'],
                "consensus": synthesized['consensus'],
                "references": verified_references,
                "reliability": {
                    "badge": f"{discovered_urls[0]['type']}",
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "method": f"Live Retrieval ({len(extracted_pages)} Trusted Sources)"
                }
            }
            
            # 5. Cache the result
            save_to_cache(crop, disease, len(extracted_pages), payload)
            
            return payload

    except Exception as e:
        print(f"[Engine Error] Live retrieval failed: {e}")
        
    # 6. Offline Fallback
    base_payload['references'] = []
    base_payload['reliability'] = {
        "badge": "🔵 Local Knowledge Base",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": "Offline Fallback"
    }
    return base_payload
