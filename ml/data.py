"""Loading and preprocessing shared by training, evaluation and the web app."""
import csv
import gzip
import json
import os

import tensorflow as tf

IMAGE_SIZE = (224, 224)
SPLITS = "data/splits/v1/splits.csv.gz"
IMAGES = "image data"


def read_split(name, splits=SPLITS):
    """Rows of one split as dicts with sha256, path, label, group and split."""
    with gzip.open(splits, "rt", newline="") as f:
        return [row for row in csv.DictReader(f) if row["split"] == name]


def class_names(splits=SPLITS):
    with gzip.open(splits, "rt", newline="") as f:
        return sorted({row["label"] for row in csv.DictReader(f)})


def resize(image):
    """The one resize used everywhere, so training and serving cannot drift apart.

    EfficientNetB0 in Keras rescales 0-255 input itself, so no other scaling is needed.
    """
    return tf.image.resize(tf.cast(image, tf.float32), IMAGE_SIZE, antialias=True)


def augment(image):
    """Changes a phone photo could plausibly have: orientation, framing and light."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.rot90(image, tf.random.uniform([], 0, 4, tf.int32))
    side = tf.cast(tf.random.uniform([], 0.7, 1.0) * 256.0, tf.int32)
    image = tf.image.random_crop(image, [side, side, 3])
    image = tf.cast(image, tf.float32)
    image = tf.image.random_brightness(image, 38.0)
    image = tf.image.random_contrast(image, 0.75, 1.25)
    image = tf.image.random_saturation(tf.clip_by_value(image, 0, 255) / 255.0, 0.75, 1.25) * 255.0
    return tf.clip_by_value(image, 0, 255)


def dataset(rows, names, batch=32, training=False, use_augmentation=False, seed=42, images=IMAGES):
    index = {n: i for i, n in enumerate(names)}
    paths = [os.path.join(images, r["path"]) for r in rows]
    labels = [index[r["label"]] for r in rows]

    def load(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), 3, expand_animations=False)
        image.set_shape([None, None, 3])
        if use_augmentation:
            image = augment(image)
        return resize(image), tf.one_hot(label, len(names))
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=seed)
    return ds.map(load, tf.data.AUTOTUNE).batch(batch).prefetch(4)


def write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(value, f, indent=2)
        f.write("\n")
