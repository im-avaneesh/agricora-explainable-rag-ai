"""Load the trained classifier and turn an image file into calibrated predictions."""
import json
import os
import threading

import numpy as np
from PIL import Image, ImageOps

from ml.calibration import apply_temperature
from ml.data import resize


MAX_PIXELS = 50_000_000    # a small file can unpack into an image that fills the memory


class Predictor:
    """Expects model.keras, classes.json and calibration.json in model_dir."""

    def __init__(self, model_dir):
        path = os.path.join(model_dir, "model.keras")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No trained model at {path}. See 'Get the model' in README.md.")
        from keras.models import load_model
        self.model = load_model(path, compile=False)
        with open(os.path.join(model_dir, "classes.json")) as f:
            self.classes = json.load(f)
        with open(os.path.join(model_dir, "calibration.json")) as f:
            calibration = json.load(f)
        self.temperature = calibration["temperature"]
        self.threshold = calibration["threshold"]
        if self.model.output_shape[-1] != len(self.classes):
            raise ValueError("classes.json does not match the model output size")

    @staticmethod
    def load_image(path):
        """Upright RGB pixels. Phones store rotation in EXIF, which Keras would ignore.

        Raises ValueError for anything that is not a readable image of a sensible size.
        """
        try:
            with Image.open(path) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError("The image has too many pixels")
                return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        except (OSError, SyntaxError, Image.DecompressionBombError) as error:
            raise ValueError("Not a readable image") from error

    def preprocess(self, path):
        return resize(self.load_image(path)).numpy()[None]

    def predict(self, path):
        probs = apply_temperature(self.model(self.preprocess(path), training=False).numpy(), self.temperature)[0]
        order = np.argsort(probs)[::-1][:3]
        top = [self._describe(int(i), float(probs[i])) for i in order]
        return {**top[0], "top_3": top, "uncertain": top[0]["confidence"] < self.threshold}

    def _describe(self, index, confidence):
        crop, disease = self.classes[index].split("___")
        return {"index": index, "class_name": self.classes[index], "crop": crop, "disease": disease,
                "confidence": confidence}


_predictors = {}
_lock = threading.Lock()


def get_predictor(model_dir):
    """Load each model once per process."""
    with _lock:
        if model_dir not in _predictors:
            _predictors[model_dir] = Predictor(model_dir)
        return _predictors[model_dir]
