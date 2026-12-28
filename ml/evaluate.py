"""Score the installed model on the test split. Run once, after every choice is final.

    python -m ml.evaluate

Confidence intervals resample whole leaf groups, because photos of one leaf are
not independent. Resampling single images would make the intervals too narrow.
"""
import json
import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from ml.calibration import apply_temperature, ece
from ml.data import class_names, dataset, read_split, write_json

MODEL = "models/v2"
OUT = "reports/test"
REPEATS = 2000


def group_bootstrap(groups, metric, seed=42):
    """95% interval of metric(indices) over resampled groups."""
    rng = np.random.default_rng(seed)
    order = np.argsort(groups, kind="stable")
    members = np.split(order, np.unique(np.asarray(groups)[order], return_index=True)[1][1:])
    values = [metric(np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]))
              for _ in range(REPEATS)]
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def macro_f1(y, pred, labels):
    return f1_score(y, pred, labels=labels, average="macro", zero_division=0)


def plot_confusion(matrix, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    share = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    short = [n.replace("___", ": ") for n in names]
    figure, axis = plt.subplots(figsize=(15, 14))
    image = axis.imshow(share, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(names)), short, rotation=90, fontsize=7)
    axis.set_yticks(range(len(names)), short, fontsize=7)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Test set confusion matrix, as a share of each true class")
    figure.colorbar(image, shrink=0.6)
    figure.tight_layout()
    figure.savefig(path, dpi=110)


def main():
    if os.path.exists(f"{OUT}/metrics.json"):
        raise SystemExit("The test set was already used. Delete reports/test only to reproduce the same model's result.")
    with open(f"{MODEL}/classes.json") as f:
        names = json.load(f)
    if names != class_names():
        raise SystemExit("The model's classes do not match the splits.")
    with open(f"{MODEL}/calibration.json") as f:
        calibration = json.load(f)
    rows = read_split("test")
    y = np.array([names.index(r["label"]) for r in rows])
    groups = np.array([int(r["group"]) for r in rows])
    crops = np.array([r["label"].split("___")[0] for r in rows])
    model = tf.keras.models.load_model(f"{MODEL}/model.keras", compile=False)
    raw = model.predict(dataset(rows, names), verbose=0)
    probs = apply_temperature(raw, calibration["temperature"])
    pred = probs.argmax(1)
    correct = pred == y

    def scores(mask):
        labels = sorted(set(y[mask]))
        yy, pp, gg = y[mask], pred[mask], groups[mask]
        return {"images": int(mask.sum()), "leaf_groups": len(set(gg)),
                "accuracy": round(float((yy == pp).mean()), 4),
                "accuracy_ci95": group_bootstrap(gg, lambda i: (yy[i] == pp[i]).mean()),
                "macro_f1": round(float(macro_f1(yy, pp, labels)), 4)}
    everything = np.ones(len(y), bool)
    accepted = probs.max(1) >= calibration["threshold"]
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=range(len(names)), zero_division=0)
    overall = scores(everything)
    # Average only the classes drawn. A class with one leaf group is often absent from a resample.
    overall["macro_f1_ci95"] = group_bootstrap(groups, lambda i: macro_f1(y[i], pred[i], sorted(set(y[i]))))
    metrics = {
        "run": calibration["run"], "split": "test", "overall": overall,
        "field_photos_cassava": scores(crops == "Cassava"),
        "rice": scores(crops == "Rice"),
        "other_crops": scores((crops != "Cassava") & (crops != "Rice")),
        "calibration": {"ece_raw": round(ece(raw, y), 4), "ece_calibrated": round(ece(probs, y), 4)},
        "uncertain_rule": {"threshold": calibration["threshold"], "share_answered": round(float(accepted.mean()), 4),
                           "accuracy_when_answered": round(float(correct[accepted].mean()), 4),
                           "accuracy_when_uncertain": round(float(correct[~accepted].mean()), 4) if (~accepted).any() else None},
        "per_crop": {c: {"images": int((crops == c).sum()), "accuracy": round(float(correct[crops == c].mean()), 4),
                         "share_answered": round(float(accepted[crops == c].mean()), 4)} for c in sorted(set(crops))},
        "per_class": {n: {"precision": round(float(precision[i]), 4), "recall": round(float(recall[i]), 4),
                          "f1": round(float(f1[i]), 4), "images": int(support[i]),
                          "leaf_groups": len(set(groups[y == i]))} for i, n in enumerate(names)},
    }
    write_json(f"{OUT}/metrics.json", metrics)
    matrix = confusion_matrix(y, pred, labels=range(len(names)))
    np.savetxt(f"{OUT}/confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
    plot_confusion(matrix, names, f"{OUT}/confusion_matrix.png")
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("per_class", "per_crop")}, indent=2))


if __name__ == "__main__":
    main()
