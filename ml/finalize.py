"""Choose the best run on validation macro F1, calibrate it, and install it in models/v2.

Reads the train and validation splits only.

    python -m ml.finalize
"""
import glob
import json
import os
import shutil

import numpy as np
import tensorflow as tf

from ml.calibration import apply_temperature, ece, fit_temperature, pick_threshold
from ml.data import class_names, dataset, read_split, write_json

TARGET_ACCURACY = 0.97   # wanted accuracy among predictions the app does not call uncertain
OUT = "models/v2"


def main():
    runs = []
    for path in sorted(glob.glob("reports/runs/*.json")):
        with open(path) as f:
            runs.append(json.load(f))
    best = max(runs, key=lambda r: r["macro_f1"])
    print("Validation macro F1:", {r["run"]: round(r["macro_f1"], 4) for r in runs}, "->", best["run"])
    names, rows = class_names(), read_split("validation")
    source = f"artifacts/models/{best['run']}/model.keras"
    model = tf.keras.models.load_model(source, compile=False)
    probs = model.predict(dataset(rows, names), verbose=0)
    y = np.array([names.index(r["label"]) for r in rows])
    temperature = fit_temperature(probs, y)
    calibrated = apply_temperature(probs, temperature)
    threshold = pick_threshold(calibrated, y, TARGET_ACCURACY)
    accepted = calibrated.max(1) >= threshold
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(f"{OUT}/model.keras"):
        raise SystemExit(f"{OUT}/model.keras already exists. Models are never overwritten.")
    shutil.copy(source, f"{OUT}/model.keras")
    write_json(f"{OUT}/classes.json", names)
    result = {"run": best["run"], "fitted_on": "validation", "temperature": round(temperature, 2), "threshold": threshold,
              "target_accuracy": TARGET_ACCURACY,
              "ece_before": round(ece(probs, y), 4), "ece_after": round(ece(calibrated, y), 4),
              "validation_accuracy_when_accepted": round(float((calibrated.argmax(1) == y)[accepted].mean()), 4),
              "validation_share_accepted": round(float(accepted.mean()), 4)}
    write_json(f"{OUT}/calibration.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
