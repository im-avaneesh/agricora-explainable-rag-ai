import json

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from services.vision import gradcam, quality
from services.vision.predictor import Predictor


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    """A tiny untrained network with the same head as the real model."""
    folder = tmp_path_factory.mktemp("model")
    inputs = tf.keras.Input((224, 224, 3))
    x = tf.keras.layers.Conv2D(4, 3, strides=16, activation="relu")(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    tf.keras.Model(inputs, tf.keras.layers.Dense(3, activation="softmax")(x)).save(folder / "model.keras")
    (folder / "classes.json").write_text(json.dumps(["apple___rust", "apple___healthy", "Rice___Hispa"]))
    (folder / "calibration.json").write_text(json.dumps({"temperature": 1.5, "threshold": 1.1}))
    return str(folder)


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "leaf.jpg"
    pixels = np.random.default_rng(0).integers(0, 255, (300, 400, 3), np.uint8)
    exif = Image.Exif()
    exif[0x0112] = 6      # taken with the phone turned
    Image.fromarray(pixels).save(path, exif=exif)
    return str(path)


def test_predictions_are_ranked_and_thresholded(model_dir, photo):
    result = Predictor(model_dir).predict(photo)
    confidences = [p["confidence"] for p in result["top_3"]]
    assert confidences == sorted(confidences, reverse=True) and np.isclose(sum(confidences), 1)
    assert result["uncertain"] is True      # the threshold of 1.1 is unreachable


def test_phone_rotation_is_applied(photo):
    assert Predictor.load_image(photo).shape == (400, 300, 3)


def test_huge_and_broken_images_are_refused(tmp_path, monkeypatch):
    path = tmp_path / "a.png"
    Image.new("RGB", (100, 100)).save(path)
    monkeypatch.setattr("services.vision.predictor.MAX_PIXELS", 5000)
    with pytest.raises(ValueError, match="too many pixels"):
        Predictor.load_image(str(path))
    path.write_bytes(b"\x89PNG\r\n\x1a\nbroken")
    with pytest.raises(ValueError, match="readable"):
        Predictor.load_image(str(path))


def test_missing_model_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        Predictor(str(tmp_path))


def test_heatmap_range(model_dir, photo, tmp_path):
    predictor = Predictor(model_dir)
    heatmap = gradcam.compute_heatmap(predictor.model, predictor.preprocess(photo), 0)
    assert heatmap.shape == (224, 224) and heatmap.min() >= 0 and heatmap.max() <= 1
    assert (tmp_path / gradcam.save_overlay(predictor, photo, 0, str(tmp_path))).exists()


def test_quality_flags_a_dark_photo():
    assert "too dark" in quality.assess(np.zeros((300, 300, 3), np.uint8))["status"]
