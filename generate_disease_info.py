import json
import os

with open('models/class_indices.json', 'r') as f:
    classes = json.load(f)

disease_info = {}
for cls in classes.keys():
    crop, disease = cls.split('___')
    is_healthy = 'Healthy' in disease
    
    if is_healthy:
        disease_info[cls] = {
            "description": f"This is a healthy {crop} leaf.",
            "symptoms": "None. The plant is healthy.",
            "causes": "N/A",
            "organic_treatment": "No treatment required. Maintain proper watering and nutrition.",
            "chemical_treatment": "None",
            "prevention": "Continue regular care, adequate sunlight, and proper soil management."
        }
    else:
        disease_name = disease.replace('_', ' ')
        disease_info[cls] = {
            "description": f"The {crop} plant is infected with {disease_name}.",
            "symptoms": f"Common symptoms include spots, lesions, or discoloration typical of {disease_name}.",
            "causes": f"Usually caused by fungal, bacterial, or viral pathogens specific to {disease_name}.",
            "organic_treatment": "Remove infected leaves. Apply neem oil or copper-based fungicides if applicable.",
            "chemical_treatment": "Use targeted chemical fungicides or bactericides suitable for the pathogen.",
            "prevention": "Ensure good air circulation, avoid overhead watering, and practice crop rotation."
        }

os.makedirs('data', exist_ok=True)
with open('data/disease_info.json', 'w') as f:
    json.dump(disease_info, f, indent=4)
