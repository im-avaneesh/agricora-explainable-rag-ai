import json
import os
from tensorflow.keras.models import load_model # type: ignore

def generate_config():
    model_path = "models/trained_model.keras"
    if not os.path.exists(model_path):
        print("Model not found. Cannot compute parameters.")
        return
        
    print("Loading model to compute parameters...")
    model = load_model(model_path)
    
    trainable_count = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_count = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    
    config = {
        "Model architecture": "EfficientNetB0 (Transfer Learning)",
        "Image size": [224, 224, 3],
        "Batch size": 32,
        "Optimizer": "Adam",
        "Learning rate": "Head: 0.001, Fine-tuning: 1e-4",
        "Loss function": "categorical_crossentropy",
        "Metrics": ["accuracy"],
        "Number of epochs": "3 (head) + 3 (fine-tuning)",
        "EarlyStopping settings": {
            "monitor": "val_loss",
            "patience": 3,
            "restore_best_weights": True
        },
        "ReduceLROnPlateau settings": {
            "monitor": "val_loss",
            "factor": 0.5,
            "patience": 2,
            "min_lr": 1e-06
        },
        "ModelCheckpoint settings": {
            "monitor": "val_loss",
            "save_best_only": True
        },
        "Dataset size": 53698,
        "Number of classes": 29,
        "Train/Validation split": "80/20 (validation_split=0.2)",
        "Total trainable parameters": int(trainable_count),
        "Total non-trainable parameters": int(non_trainable_count)
    }
    
    config_path = "models/training_config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)
        
    print(f"Successfully generated {config_path}")

if __name__ == "__main__":
    import tensorflow as tf
    generate_config()
