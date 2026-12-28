"""These tests fail if any image or leaf group appears in more than one split."""
import collections
import csv
import gzip
import os

import numpy as np
import pytest

from ml import build_splits
from ml.data import SPLITS


@pytest.fixture(scope="module")
def rows():
    with gzip.open(SPLITS, "rt", newline="") as f:
        return list(csv.DictReader(f))


def spans(rows, key):
    found = collections.defaultdict(set)
    for row in rows:
        found[row[key]].add(row["split"])
    return [k for k, v in found.items() if len(v) > 1]


def test_no_image_is_listed_twice(rows):
    assert len({r["sha256"] for r in rows}) == len(rows) == 39114


def test_no_leaf_group_spans_two_splits(rows):
    assert spans(rows, "group") == []


def test_leak_check_detects_a_leak(rows):
    leaky = rows + [dict(next(r for r in rows if r["split"] == "train"), split="test")]
    assert spans(leaky, "sha256") and spans(leaky, "group")


def test_every_class_is_in_every_split(rows):
    assert {r["split"] for r in rows} == {"train", "validation", "test"}
    seen = {(r["label"], r["split"]) for r in rows}
    assert len({r["label"] for r in rows}) == 44 and len(seen) == 44 * 3


@pytest.mark.skipif(not os.path.isdir("image data"), reason="the full image dataset is not installed")
def test_files_on_disk_match_the_split_file(rows):
    import hashlib
    for row in np.random.default_rng(0).choice(rows, 300, replace=False):
        with open(os.path.join("image data", row["path"]), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == row["sha256"]


def test_camera_series_ignores_copy_suffix():
    assert build_splits.camera_series("a/b/c/x___RS_HL 12 copy 2.jpg") == ("RS_HL ", 12)
    assert build_splits.camera_series("a/b/c/x___RS_HL 12.JPG") == ("RS_HL ", 12)


def test_conflicting_labels_are_rejected(tmp_path):
    for disease in ("rust", "scab"):
        folder = tmp_path / "train" / "apple" / disease
        folder.mkdir(parents=True)
        (folder / "a.jpg").write_bytes(b"same bytes")
    with pytest.raises(ValueError, match="conflicting"):
        build_splits.unique_images(str(tmp_path))


def test_groups_join_transitively_and_stay_whole():
    groups, _ = build_splits.group_ids(5, [(0, 1, "x"), (1, 2, "x")])
    assert groups == [0, 0, 0, 3, 4]
    labels = np.array(["a", "b"] * 100)
    groups = [i // 4 for i in range(200)]
    split = build_splits.assign(labels, groups)
    assert all(len(set(split[i:i + 4])) == 1 for i in range(0, 200, 4))
    assert (split == build_splits.assign(labels, groups)).all()
