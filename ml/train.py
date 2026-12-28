"""Train one configuration on the clean splits.

    python -m ml.train baseline
    python -m ml.train augment

Each configuration changes one thing from the one before it. Only the train and
validation splits are read here. The test split is used once, by ml/evaluate.py.
Weights go to artifacts/models/<run>/ and validation results to reports/runs/<run>.json.
"""
import argparse
import os
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score

from ml.data import class_names, dataset, read_split, write_json

RUNS = {
    # The original training recipe: 3 head epochs, 3 fine-tuning epochs, last 20 layers.
    "baseline":  dict(augment=False, fine_epochs=3,  unfreeze=20),
    "augment":   dict(augment=True,  fine_epochs=3,  unfreeze=20),
    "longer":    dict(augment=True,  fine_epochs=12, unfreeze=20),
    "unfreeze":  dict(augment=True,  fine_epochs=12, unfreeze=100),
}
HEAD_EPOCHS = 3
BATCH = 32
SEED = 42


def build(n_classes):
    base = tf.keras.applications.EfficientNetB0(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base.trainable = False
    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    x = tf.keras.layers.Dropout(0.2)(x)
    out = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(base.input, out), base


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", choices=RUNS)
    ap.add_argument("--limit", type=int, help="use only N images per split, for a quick check")
    args = ap.parse_args()
    cfg = RUNS[args.run]
    out = f"artifacts/models/{args.run}" + ("-smoke" if args.limit else "")
    if os.path.exists(f"{out}/model.keras") and not args.limit:
        raise SystemExit(f"{out} already exists. Runs are never overwritten.")
    os.makedirs(out, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)

    names = class_names()
    train, val = read_split("train"), read_split("validation")
    if args.limit:
        rng = np.random.default_rng(SEED)
        train = [train[i] for i in rng.choice(len(train), args.limit, replace=False)]
        val = [val[i] for i in rng.choice(len(val), args.limit, replace=False)]
    y = np.array([names.index(r["label"]) for r in train])
    counts = np.bincount(y, minlength=len(names))
    weights = {i: len(y) / (len(names) * max(c, 1)) for i, c in enumerate(counts)}
    train_ds = dataset(train, names, BATCH, training=True, use_augmentation=cfg["augment"], seed=SEED)
    val_ds = dataset(val, names, BATCH)

    model, base = build(len(names))
    checkpoint = tf.keras.callbacks.ModelCheckpoint(f"{out}/model.keras", monitor="val_loss", save_best_only=True)

    def callbacks():
        return [checkpoint,
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3),
                tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)]

    start = time.time()
    model.compile(tf.keras.optimizers.legacy.Adam(1e-3), "categorical_crossentropy", ["accuracy"])
    head = model.fit(train_ds, validation_data=val_ds, epochs=HEAD_EPOCHS, class_weight=weights,
                     callbacks=callbacks(), verbose=2)
    for layer in base.layers[-cfg["unfreeze"]:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
    model.compile(tf.keras.optimizers.legacy.Adam(1e-4), "categorical_crossentropy", ["accuracy"])
    fine = model.fit(train_ds, validation_data=val_ds, epochs=cfg["fine_epochs"], class_weight=weights,
                     callbacks=callbacks(), verbose=2)
    seconds = time.time() - start

    best = tf.keras.models.load_model(f"{out}/model.keras", compile=False)
    probs = best.predict(val_ds, verbose=0)
    y_val = np.array([names.index(r["label"]) for r in val])
    pred = probs.argmax(1)
    result = {
        "run": args.run, "config": {**cfg, "head_epochs": HEAD_EPOCHS, "batch": BATCH, "seed": SEED},
        "split": "validation", "images": len(val),
        "accuracy": float((pred == y_val).mean()),
        "macro_f1": float(f1_score(y_val, pred, average="macro", zero_division=0)),
        "train_seconds": round(seconds),
        "history": {k: [float(v) for v in head.history[k] + fine.history[k]]
                    for k in ("loss", "accuracy", "val_loss", "val_accuracy")},
    }
    write_json(f"{out}/result.json" if args.limit else f"reports/runs/{args.run}.json", result)
    print({k: result[k] for k in ("run", "accuracy", "macro_f1", "train_seconds")})


if __name__ == "__main__":
    main()
