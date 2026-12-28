"""Build leak-free train/validation/test splits from the original image folders.

The original folders share most of their files, so any score measured on them is
invalid. This script ignores the old split assignment and starts again:

1. Remove byte-identical files (SHA-256).
2. Group images that probably show the same leaf. Two images are linked when
   a. their ImageNet embeddings have cosine similarity >= 0.95, or
   b. their perceptual hashes differ by <= 2 of 64 bits under any flip/rotation, or
   c. they come from the same camera series, are <= 5 shots apart, and have
      cosine similarity >= 0.80 (the same leaf photographed again).
3. Assign whole groups to one split, stratified by class (about 70/15/15).

The original images are only read. Usage:
    python -m ml.build_splits --images "image data" --out data/splits/v1
"""
import argparse
import collections
import csv
import gzip
import hashlib
import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

SEED = 42
EVAL_SHARE = 0.15      # of each class, for validation and again for test
COS_DUPLICATE = 0.95
HASH_BITS = 2
SERIES_GAP = 5
COS_SERIES = 0.80
EXTENSIONS = (".jpg", ".jpeg", ".png")


def unique_images(root):
    """Return {sha256: relative path}. Raise if one image has two labels."""
    found = collections.defaultdict(list)
    total = 0
    for folder, dirs, names in os.walk(root):
        dirs.sort()
        for name in sorted(names):
            if name.lower().endswith(EXTENSIONS):
                path = os.path.join(folder, name)
                with open(path, "rb") as f:
                    digest = hashlib.sha256(f.read()).hexdigest()
                found[digest].append(os.path.relpath(path, root))
                total += 1
    conflicts = {h: p for h, p in found.items() if len({label_of(x) for x in p}) > 1}
    if conflicts:
        raise ValueError(f"{len(conflicts)} identical images have conflicting labels: {conflicts}")
    return {h: sorted(p)[0] for h, p in sorted(found.items())}, total


def label_of(rel_path):
    _split, crop, disease, _name = rel_path.split(os.sep)
    return f"{crop}___{disease}"


def camera_series(rel_path):
    """'<uuid>___FREC_Scab 3335.JPG' -> ('FREC_Scab ', 3335). 'copy' suffixes are ignored."""
    name = os.path.basename(rel_path).split("___")[-1]
    match = re.search(r"(\d+)(?: copy(?: \d+)?)?\.\w+$", name)
    return (name[:match.start()], int(match.group(1))) if match else (name, None)


def _phash(gray):
    from scipy.fft import dctn
    low = dctn(gray.astype(np.float32), norm="ortho")[:8, :8].ravel()
    bits = (low > np.median(low[1:])).astype(np.uint64)
    return int((bits << np.arange(64, dtype=np.uint64)).sum())


def perceptual_hashes(paths):
    """64-bit DCT hash of each image under all 8 flips and rotations."""
    def one(path):
        gray = cv2.resize(cv2.imread(path, cv2.IMREAD_GRAYSCALE), (32, 32), interpolation=cv2.INTER_AREA)
        return [_phash(np.rot90(m, k)) for m in (gray, gray[:, ::-1]) for k in range(4)]
    with ThreadPoolExecutor(8) as pool:
        return np.array(list(pool.map(one, paths)), dtype=np.uint64)


def embeddings(paths, cache):
    """L2-normalised ImageNet EfficientNetB0 features. Never uses our own model."""
    if cache and os.path.exists(cache):
        data = np.load(cache)
        if list(data["paths"]) == list(paths):
            return data["x"]
    import tensorflow as tf

    def load(path):
        image = tf.io.decode_image(tf.io.read_file(path), 3, expand_animations=False)
        return tf.image.resize(image, (224, 224))
    model = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", pooling="avg")
    ds = tf.data.Dataset.from_tensor_slices(list(paths)).map(load, 8).batch(64).prefetch(4)
    x = model.predict(ds, verbose=2)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, paths=np.array(paths), x=x)
    return x


def link_pairs(rel_paths, hashes, x):
    """Yield (i, j, reason) for images that must stay in one split. Compared within a crop."""
    popcount = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)
    crops = np.array([p.split(os.sep)[1] for p in rel_paths])
    labels = [label_of(p) for p in rel_paths]
    series = [camera_series(p) for p in rel_paths]
    for crop in sorted(set(crops)):
        idx = np.where(crops == crop)[0]
        sim = x[idx] @ x[idx].T
        for a, b in zip(*np.where(np.triu(sim, 1) >= COS_DUPLICATE)):
            yield idx[a], idx[b], "embedding"
        local = hashes[idx]
        for a in range(len(idx)):
            best = np.full(len(idx), 64, np.uint8)
            for k in range(8):
                bits = (local[:, k] ^ local[a, 0]).view(np.uint16).reshape(-1, 4)
                best = np.minimum(best, popcount[bits].sum(1).astype(np.uint8))
            for b in np.where(best[a + 1:] <= HASH_BITS)[0] + a + 1:
                yield idx[a], idx[b], "perceptual_hash"
        shots = collections.defaultdict(list)
        for a, i in enumerate(idx):
            name, number = series[i]
            if number is not None:
                shots[(labels[i], name)].append((number, a))
        for items in shots.values():
            items.sort()
            for n, (number, a) in enumerate(items):
                for other, b in items[n + 1:]:
                    if other - number > SERIES_GAP:
                        break
                    if other == number or sim[a, b] >= COS_SERIES:
                        yield idx[a], idx[b], "camera_series"


def group_ids(n, pairs):
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    reasons = collections.Counter()
    for a, b, reason in pairs:
        reasons[reason] += 1
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)
    return [int(find(i)) for i in range(n)], reasons


def assign(labels, groups):
    """Fill a test and a validation quota per class with whole groups, chosen at random.

    A group larger than a third of its class quota goes to train, so one long
    camera series cannot dominate an evaluation set.
    """
    labels = np.asarray(labels)
    members = collections.defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    by_class = collections.defaultdict(list)
    for g, items in sorted(members.items()):
        majority = sorted(collections.Counter(labels[items]).items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        by_class[majority].append(g)
    split = np.full(len(labels), "train", dtype="<U10")
    rng = np.random.default_rng(SEED)
    for label in sorted(by_class):
        quota = EVAL_SHARE * (labels == label).sum()
        filled = {"test": 0, "validation": 0}
        order = [int(g) for g in rng.permutation(by_class[label])]
        for g in order:
            size = len(members[g])
            name = min(filled, key=filled.get)
            if size <= quota / 3 and filled[name] + size <= quota:
                split[members[g]] = name
                filled[name] += size
        # Classes made of a few long series: accept larger groups, smallest first.
        for g in sorted(order, key=lambda g: len(members[g])):
            name = min(filled, key=filled.get)
            if filled[name] >= quota / 2:
                break
            size = len(members[g])
            if split[members[g][0]] == "train" and size <= 1.5 * quota:
                split[members[g]] = name
                filled[name] += size
    return split


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default="image data")
    ap.add_argument("--out", default="data/splits/v1")
    ap.add_argument("--cache", default="artifacts/embeddings.npz")
    args = ap.parse_args()
    if os.path.exists(os.path.join(args.out, "splits.csv.gz")):
        raise SystemExit(f"{args.out} already exists. Use a new version folder.")

    images, total = unique_images(args.images)
    digests, rel = list(images), list(images.values())
    full = [os.path.join(args.images, p) for p in rel]
    labels = np.array([label_of(p) for p in rel])
    print(f"{total} files, {len(rel)} unique")
    x = embeddings(full, args.cache)
    groups, reasons = group_ids(len(rel), link_pairs(rel, perceptual_hashes(full), x))
    split = assign(labels, groups)

    os.makedirs(args.out)
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["sha256", "path", "label", "group", "split"])
    writer.writerows(zip(digests, rel, labels, groups, split))
    with open(os.path.join(args.out, "splits.csv.gz"), "wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            f.write(text.getvalue().encode())

    sizes = collections.Counter(groups)
    by_group = collections.defaultdict(set)
    for g, label in zip(groups, labels):
        by_group[g].add(label)
    per_class = {c: {s: int(((labels == c) & (split == s)).sum()) for s in ("train", "validation", "test")}
                 for c in sorted(set(labels))}
    summary = {
        "seed": SEED, "files": total, "unique_images": len(rel), "exact_duplicates_removed": total - len(rel),
        "rules": {"cos_duplicate": COS_DUPLICATE, "hash_bits": HASH_BITS, "series_gap": SERIES_GAP, "cos_series": COS_SERIES},
        "links": dict(reasons), "groups": len(sizes),
        "images_sharing_a_group": sum(v for v in sizes.values() if v > 1),
        "largest_groups": [v for _, v in sizes.most_common(5)],
        "groups_with_mixed_labels": sum(len(v) > 1 for v in by_group.values()),
        "split_sizes": {s: int((split == s).sum()) for s in ("train", "validation", "test")},
        "per_class": per_class,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_class"}, indent=2))
    print("smallest test classes:", sorted((v["test"], c) for c, v in per_class.items())[:6])


if __name__ == "__main__":
    main()
