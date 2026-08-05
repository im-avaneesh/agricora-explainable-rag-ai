import os
import glob
from collections import defaultdict

def analyze_dataset(base_path):
    train_dir = os.path.join(base_path, 'train')
    if not os.path.exists(train_dir):
        print(f"Error: {train_dir} does not exist.")
        return

    classes = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    classes.sort()
    
    total_classes = len(classes)
    
    class_counts = {}
    extensions = set()
    empty_folders = []
    
    for cls in classes:
        cls_path = os.path.join(train_dir, cls)
        files = [f for f in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path, f)) and not f.startswith('.')]
        
        if len(files) == 0:
            empty_folders.append(cls)
        
        class_counts[cls] = len(files)
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext:
                extensions.add(ext)

    print(f"Total Classes: {total_classes}")
    print("\nClass Names:")
    for cls in classes:
        print(f"- {cls}")
        
    print("\nSupported Image Formats Detected:")
    print(", ".join(extensions))
    
    print("\nImages per class:")
    for cls, count in class_counts.items():
        print(f"{cls}: {count}")
        
    print("\nEmpty Folders:")
    if empty_folders:
        for f in empty_folders:
            print(f"- {f}")
    else:
        print("None")
        
    total_images = sum(class_counts.values())
    print(f"\nTotal Images: {total_images}")
    
    if total_classes > 0:
        avg_images = total_images / total_classes
        print(f"Average Images per Class: {avg_images:.2f}")
        max_class = max(class_counts, key=class_counts.get)
        min_class = min(class_counts, key=class_counts.get)
        print(f"Max class: {max_class} ({class_counts[max_class]})")
        print(f"Min class: {min_class} ({class_counts[min_class]})")
        
        ratio = class_counts[max_class] / class_counts[min_class] if class_counts[min_class] > 0 else float('inf')
        print(f"Imbalance Ratio (Max/Min): {ratio:.2f}")

if __name__ == "__main__":
    analyze_dataset("dataset")
