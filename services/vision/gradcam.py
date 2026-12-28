"""Grad-CAM: which parts of the image raised the score of the predicted class."""
import os
import uuid

import cv2
import numpy as np
import tensorflow as tf


def compute_heatmap(model, batch, class_index):
    """Return a float heatmap in [0, 1] with the spatial size of the input.

    The gradient is taken from the class score before softmax. After softmax the
    gradient vanishes when the model is very confident.
    """
    conv = next(layer for layer in reversed(model.layers) if len(layer.output_shape) == 4)
    dense = model.layers[-1]
    with tf.device("/CPU:0"):
        probe = tf.keras.Model(model.inputs, [conv.output, dense.input])
        with tf.GradientTape() as tape:
            features, pooled = probe(tf.convert_to_tensor(batch), training=False)
            score = tf.linalg.matvec(pooled, dense.kernel[:, class_index])
        gradients = tape.gradient(score, features)
        weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0].numpy()
    cam = cv2.resize(cam, (batch.shape[2], batch.shape[1]))
    return cam / cam.max() if cam.max() > 0 else cam


def save_overlay(predictor, image_path, class_index, folder):
    """Write the heatmap over the image and return the file name."""
    batch = predictor.preprocess(image_path)
    heatmap = compute_heatmap(predictor.model, batch, class_index)
    colour = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    image = cv2.cvtColor(np.clip(batch[0], 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    name = f"heatmap_{uuid.uuid4().hex}.jpg"
    cv2.imwrite(os.path.join(folder, name), cv2.addWeighted(image, 0.5, colour, 0.5, 0))
    return name
