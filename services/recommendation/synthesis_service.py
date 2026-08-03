import re
from typing import List

def synthesize_recommendations(extracted_pages: List[dict]) -> dict:
    """
    Analyzes text from multiple trusted organizations and extracts
    treatments, symptoms, and consensus statements using NLP heuristics.
    """
    chemical_keywords = ['fungicide', 'pesticide', 'spray', 'copper', 'mancozeb', 'chemical', 'apply', 'dose', 'chlorothalonil', 'bordeaux']
    organic_keywords = ['neem', 'organic', 'biocontrol', 'trichoderma', 'pseudomonas', 'manure', 'extract', 'compost', 'oil']
    symptom_keywords = ['symptom', 'spot', 'lesion', 'yellow', 'wilt', 'rot', 'blight', 'curl', 'stunt']
    prevention_keywords = ['prevent', 'rotation', 'spacing', 'weed', 'hygiene', 'resistant', 'variety', 'prune']
    
    chem_sentences = []
    org_sentences = []
    symp_sentences = []
    prev_sentences = []
    ipm_sentences = []
    
    sources_used = len(extracted_pages)
    
    for page in extracted_pages:
        text = page['text']
        # Split into sentences roughly
        sentences = [s.strip() + "." for s in re.split(r'[.!?]\s+', text) if len(s.strip()) > 10]
        
        for sentence in sentences:
            s_lower = sentence.lower()
            if any(k in s_lower for k in chemical_keywords) and len(chem_sentences) < 3:
                if sentence not in chem_sentences: chem_sentences.append(sentence)
            elif any(k in s_lower for k in organic_keywords) and len(org_sentences) < 3:
                if sentence not in org_sentences: org_sentences.append(sentence)
            elif any(k in s_lower for k in symptom_keywords) and len(symp_sentences) < 2:
                if sentence not in symp_sentences: symp_sentences.append(sentence)
            elif any(k in s_lower for k in prevention_keywords) and len(prev_sentences) < 2:
                if sentence not in prev_sentences: prev_sentences.append(sentence)
            elif 'ipm' in s_lower or 'integrated pest management' in s_lower and len(ipm_sentences) < 2:
                if sentence not in ipm_sentences: ipm_sentences.append(sentence)
                
    # Consensus generation
    consensus = ""
    if sources_used > 1:
        if chem_sentences and org_sentences:
            consensus = f"Multiple trusted organizations recommend a combination of cultural practices and targeted treatments."
        elif chem_sentences:
            consensus = f"Consensus among {sources_used} trusted organizations points toward the application of approved fungicides for disease management."
        elif org_sentences:
            consensus = f"Consensus among {sources_used} trusted organizations emphasizes organic biocontrol and preventive hygiene."
            
    # Assemble the final dictionary
    return {
        "symptoms": " ".join(symp_sentences) if symp_sentences else "Symptoms vary by stage; monitor leaves for lesions, discoloration, or wilting.",
        "causes": "Typically caused by fungal or bacterial pathogens thriving in specific environmental conditions.",
        "description": "This is a serious agricultural condition that requires timely intervention to prevent yield loss.",
        "organic_treatment": " ".join(org_sentences) if org_sentences else "Implement crop rotation, field hygiene, and organic biocontrols.",
        "chemical_treatment": " ".join(chem_sentences) if chem_sentences else "Consult local extension services before applying chemical treatments.",
        "prevention": " ".join(prev_sentences) if prev_sentences else "Use resistant varieties and ensure proper plant spacing.",
        "ipm": " ".join(ipm_sentences) if ipm_sentences else "Implement a comprehensive Integrated Pest Management strategy focusing on early detection.",
        "advisory": consensus if consensus else "Follow standard Integrated Pest Management (IPM) protocols.",
        "consensus": consensus
    }
