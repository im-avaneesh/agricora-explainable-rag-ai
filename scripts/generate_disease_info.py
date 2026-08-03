import os
import json

def generate_disease_info(dataset_path, output_path):
    print(f"Generating disease info from: {dataset_path}")
    train_path = os.path.join(dataset_path, 'train')
    
    disease_dict = {}
    
    crops = [d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))]
    for crop in crops:
        crop_path = os.path.join(train_path, crop)
        diseases = [d for d in os.listdir(crop_path) if os.path.isdir(os.path.join(crop_path, d))]
        
        for disease in diseases:
            combined_class = f"{crop}___{disease}"
            
            # Using specific placeholders as requested by the user
            # rather than hallucinating info
            disease_dict[combined_class] = {
                "description": f"[PLACEHOLDER: Description for {crop} {disease}]",
                "symptoms": f"[PLACEHOLDER: Symptoms for {crop} {disease}]",
                "causes": f"[PLACEHOLDER: Causes for {crop} {disease}]",
                "organic_treatment": f"[PLACEHOLDER: Organic treatment for {crop} {disease}]",
                "chemical_treatment": f"[PLACEHOLDER: Chemical treatment for {crop} {disease}]",
                "prevention": f"[PLACEHOLDER: Prevention for {crop} {disease}]"
            }
            
    with open(output_path, 'w') as f:
        json.dump(disease_dict, f, indent=4)
        
    print(f"Successfully generated {output_path} with {len(disease_dict)} classes.")

if __name__ == "__main__":
    generate_disease_info(
        "/Users/avaneeshhh/project-crop_disease_detection/image data", 
        "/Users/avaneeshhh/project-crop_disease_detection/data/disease_info.json"
    )
