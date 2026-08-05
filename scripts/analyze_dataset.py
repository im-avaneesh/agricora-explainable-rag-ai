import os
from collections import defaultdict
from PIL import Image
import warnings

def analyze_dataset(dataset_path):
    print(f"Analyzing dataset at: {dataset_path}")
    
    if not os.path.exists(dataset_path):
        print("Dataset path does not exist.")
        return
        
    splits = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    print(f"1 & 2. Discovered splits: {splits}")
    
    class_stats = defaultdict(lambda: defaultdict(int))
    all_crops = set()
    all_diseases = set()
    formats = set()
    empty_folders = []
    
    for split in splits:
        split_path = os.path.join(dataset_path, split)
        crops = [d for d in os.listdir(split_path) if os.path.isdir(os.path.join(split_path, d))]
        
        for crop in crops:
            all_crops.add(crop)
            crop_path = os.path.join(split_path, crop)
            diseases = [d for d in os.listdir(crop_path) if os.path.isdir(os.path.join(crop_path, d))]
            
            if not diseases:
                empty_folders.append(os.path.join(split, crop))
                continue
                
            for disease in diseases:
                all_diseases.add(disease)
                disease_path = os.path.join(crop_path, disease)
                
                files = [f for f in os.listdir(disease_path) if os.path.isfile(os.path.join(disease_path, f)) and not f.startswith('.')]
                
                if len(files) == 0:
                    empty_folders.append(os.path.join(split, crop, disease))
                    
                for f in files:
                    ext = os.path.splitext(f)[1].lower()
                    formats.add(ext)
                    # We will treat the combination "Crop___Disease" as the unique class
                    combined_class = f"{crop}___{disease}"
                    class_stats[split][combined_class] += 1
                
    print(f"\n3. Discovered Crops ({len(all_crops)}): {sorted(list(all_crops))}")
    print(f"4. Discovered Diseases ({len(all_diseases)}): {sorted(list(all_diseases))}")
    
    total_classes = len(set(class_stats['train'].keys())) if 'train' in class_stats else 0
    print(f"5. Total classification classes (Crop + Disease combinations): {total_classes}")
    
    print("\n6. Number of images per class (in train split):")
    ref_split = 'train' if 'train' in class_stats else (splits[0] if splits else None)
    
    if ref_split:
        sorted_classes = sorted(class_stats[ref_split].items(), key=lambda x: x[1], reverse=True)
        for cls, count in sorted_classes:
            print(f"  - {cls}: {count} images")
            
        print("\n8. Class Imbalance Analysis:")
        counts = [count for _, count in sorted_classes]
        if counts:
            print(f"  - Max images in a class: {max(counts)}")
            print(f"  - Min images in a class: {min(counts)}")
            print(f"  - Ratio (Max/Min): {max(counts)/min(counts):.2f}")
            if max(counts) / min(counts) > 2.0:
                print("  - WARNING: Significant class imbalance detected.")
            else:
                print("  - Dataset is relatively balanced.")
    
    print(f"\n7. Image Formats: {formats}")
    
    print(f"\n9. Empty Folders: {len(empty_folders)}")
    for ef in empty_folders:
        print(f"  - {ef}")
        
    print("\n10. Checking for corrupted images (first 10 per class)...")
    warnings.filterwarnings('error')
    
    corrupted = 0
    if ref_split:
        for crop in all_crops:
            crop_path = os.path.join(dataset_path, ref_split, crop)
            if not os.path.exists(crop_path): continue
            
            for disease in os.listdir(crop_path):
                disease_path = os.path.join(crop_path, disease)
                if not os.path.isdir(disease_path): continue
                
                files = [f for f in os.listdir(disease_path) if os.path.isfile(os.path.join(disease_path, f))]
                for f in files[:10]:
                    if not f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')): continue
                    file_path = os.path.join(disease_path, f)
                    try:
                        with Image.open(file_path) as img:
                            img.verify()
                    except Exception as e:
                        corrupted += 1
                        print(f"  - Corrupted: {file_path} ({e})")
    
    print(f"  - Total corrupted images found in subset: {corrupted}")

if __name__ == "__main__":
    analyze_dataset("/Users/avaneeshhh/project-crop_disease_detection/image data")
