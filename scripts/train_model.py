import os
import json
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0 # type: ignore
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout # type: ignore
from tensorflow.keras.models import Model # type: ignore
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger # type: ignore
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from models.predictor import CropPredictor

def plot_training_curves(history_head, history_fine, save_path):
    # Combine histories
    acc = history_head.history['accuracy'] + history_fine.history['accuracy']
    val_acc = history_head.history['val_accuracy'] + history_fine.history['val_accuracy']
    loss = history_head.history['loss'] + history_fine.history['loss']
    val_loss = history_head.history['val_loss'] + history_fine.history['val_loss']
    
    epochs_range = range(len(acc))

    plt.figure(figsize=(16, 6))
    
    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.axvline(x=len(history_head.history['accuracy'])-1, color='r', linestyle='--', label='Start Fine Tuning')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.axvline(x=len(history_head.history['loss'])-1, color='r', linestyle='--', label='Start Fine Tuning')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def main():
    print("Starting Full Retraining Pipeline on Hierarchical Dataset...")
    start_time = time.time()
    
    dataset_path = "image data"
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    
    # 1. Discover and save class indices
    print("Discovering classes...")
    class_indices_path = os.path.join(models_dir, 'class_indices.json')
    class_indices = CropPredictor.discover_and_save_classes(dataset_path, class_indices_path)
    num_classes = len(class_indices)
    print(f"Total classes discovered: {num_classes}")
    
    # 2. Build datasets
    print("Building datasets...")
    train_gen, val_gen, test_gen, train_df = CropPredictor.build_training_pipeline(dataset_path, batch_size=32, target_size=(224, 224))
    
    # Compute Class Weights for imbalanced dataset
    from sklearn.utils.class_weight import compute_class_weight
    class_names = train_df['class_name'].values
    unique_classes = np.unique(class_names)
    weights = compute_class_weight('balanced', classes=unique_classes, y=class_names)
    class_weight = {class_indices[cls]: weight for cls, weight in zip(unique_classes, weights)}
    print("Class weights computed for imbalance handling.")
    
    # 3. Build Model (Transfer Learning)
    print("Loading EfficientNetB0 base model...")
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False  # Freeze initially
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # 4. Callbacks
    model_checkpoint_path = os.path.join(models_dir, 'trained_model.keras')
    csv_log_path = os.path.join(models_dir, 'training_log.csv')
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6),
        ModelCheckpoint(model_checkpoint_path, save_best_only=True, monitor='val_loss'),
        CSVLogger(csv_log_path, append=False)
    ]
    
    # 5. Train Classification Head
    print("Training classification head...")
    history_head = model.fit(train_gen, validation_data=val_gen, epochs=3, callbacks=callbacks, class_weight=class_weight)
    
    # 6. Fine-tune Upper Layers
    print("Fine-tuning upper layers...")
    for layer in base_model.layers[-20:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
            
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss='categorical_crossentropy', metrics=['accuracy'])
    history_fine = model.fit(train_gen, validation_data=val_gen, epochs=3, callbacks=callbacks, class_weight=class_weight)
    
    end_time = time.time()
    total_time = end_time - start_time
    
    # 7. Save History JSON & Curves
    print("Saving training artifacts...")
    full_history = {
        'head_loss': history_head.history['loss'],
        'head_val_loss': history_head.history['val_loss'],
        'head_accuracy': history_head.history['accuracy'],
        'head_val_accuracy': history_head.history['val_accuracy'],
        'fine_loss': history_fine.history['loss'],
        'fine_val_loss': history_fine.history['val_loss'],
        'fine_accuracy': history_fine.history['accuracy'],
        'fine_val_accuracy': history_fine.history['val_accuracy'],
    }
    with open(os.path.join(models_dir, 'training_history.json'), 'w') as f:
        json.dump(full_history, f, indent=4)
        
    plot_training_curves(history_head, history_fine, os.path.join(models_dir, 'training_curves.png'))
        
    # 8. Evaluate & Metrics
    print("Evaluating final model on validation set...")
    val_loss, val_accuracy = model.evaluate(val_gen)
    
    test_loss, test_accuracy = 0.0, 0.0
    if test_gen:
        print("Evaluating final model on TEST set...")
        test_loss, test_accuracy = model.evaluate(test_gen)
    else:
        # Fallback to validation if test set doesn't exist
        test_gen = val_gen
        test_loss, test_accuracy = val_loss, val_accuracy
        
    print("Generating predictions for confusion matrix & report on test set...")
    # Because test_gen has shuffle=False, we can just get its true classes
    test_gen.reset()
    y_true = test_gen.classes
    preds = model.predict(test_gen)
    y_pred = np.argmax(preds, axis=1)
        
    cm = confusion_matrix(y_true, y_pred)
    cr_dict = classification_report(y_true, y_pred, target_names=list(class_indices.keys()), output_dict=True, zero_division=0)
    cr_text = classification_report(y_true, y_pred, target_names=list(class_indices.keys()), zero_division=0)
    
    # Save Report Text
    with open(os.path.join(models_dir, 'classification_report.txt'), 'w') as f:
        f.write(cr_text)
        
    # Write model summary
    with open(os.path.join(models_dir, 'model_summary.txt'), 'w') as f:
        model.summary(print_fn=lambda x: f.write(x + '\n'))
    
    # Calculate Best Epoch info from history
    val_accs = history_head.history['val_accuracy'] + history_fine.history['val_accuracy']
    best_epoch = int(np.argmax(val_accs) + 1)
    best_val_acc = float(np.max(val_accs))
    
    model_size_mb = os.path.getsize(model_checkpoint_path) / (1024 * 1024)
    
    metrics = {
        'final_val_loss': float(val_loss),
        'final_val_accuracy': float(val_accuracy),
        'final_test_loss': float(test_loss),
        'final_test_accuracy': float(test_accuracy),
        'best_epoch': best_epoch,
        'best_val_accuracy': best_val_acc,
        'total_training_time_seconds': float(total_time),
        'model_size_mb': float(model_size_mb),
        'classification_report': cr_dict
    }
    with open(os.path.join(models_dir, 'evaluation_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # 9. Plot Confusion Matrix
    print("Saving confusion matrix plot...")
    plt.figure(figsize=(24, 24))
    sns.heatmap(cm, annot=False, cmap='Blues', xticklabels=list(class_indices.keys()), yticklabels=list(class_indices.keys()))
    plt.title('Confusion Matrix on Test Set')
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(models_dir, 'confusion_matrix.png'), dpi=300)
    
    print("\n\n==== TRAINING SUMMARY ====")
    print(f"Total Time: {total_time:.2f} seconds")
    print(f"Best Epoch: {best_epoch}")
    print(f"Best Val Accuracy: {best_val_acc:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Final Model Size: {model_size_mb:.2f} MB")
    print("All artifacts saved successfully.")

if __name__ == '__main__':
    main()
