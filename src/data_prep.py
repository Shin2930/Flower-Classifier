"""
data_prep.py - Step 1: Topic Selection & Data Preparation.

What it does:
  1) Checks that the dataset is on disk (jpg/ folder + labels + names)
     and, if the flat jpg/ folder is missing, extracts 102flowers.tgz
  2) Loads imagelabels.mat (class id 1-102 per image) and cat_to_name.json
     (class id -> english name). The labels align with the SORTED image
     filenames (image_00001.jpg ... image_08189.jpg).
  3) Keeps only the classes listed in config.FLOWER_CLASSES
  4) Splits images into train / val / test using a STRATIFIED random
     split (each class keeps the same 70/15/15 ratio, seed=42 so the
     split is reproducible)
  5) Copies the chosen images into prepared/{split}/<class_name>/ and
     saves class_names.json + dataset_meta.json (stats for the report)

Run:
    python src/data_prep.py
"""
import json
import random
import shutil
import tarfile
from pathlib import Path

import numpy as np
import scipy.io as sio

from config import (
    DATA, IMG_DIR, LABELS_FILE, NAMES_FILE, RAW_TGZ,
    CLASS_NAMES_FILE, META_FILE, PREPARED,
    FLOWER_CLASSES, SPLIT_RATIOS, SEED,
)


def unpack_if_needed() -> None:
    if not IMG_DIR.exists():
        print("[1/5] Extracting 102flowers.tgz ...")
        with tarfile.open(str(RAW_TGZ), "r:gz") as t:
            t.extractall(path=str(DATA))
    else:
        print("[1/5] data/jpg already exists - skipping unzip")


def load_labels() -> np.ndarray:
    """Return the per-image class ids (int array, length = #images)."""
    m = sio.loadmat(str(LABELS_FILE))
    return np.asarray(m["labels"]).ravel().astype(int)


def collect_class_images() -> dict[str, list[Path]]:
    """Return {class_name: [paths...]} for the chosen classes only.

    A sorted listing of image_*.jpg is aligned 1:1 with the labels
    (verified: 8189 images, 8189 labels, same order).
    """
    jpgs = sorted(IMG_DIR.glob("image_*.jpg"))
    labels = load_labels()
    if len(labels) != len(jpgs):
        raise ValueError(
            f"Label/image mismatch: {len(labels)} labels vs {len(jpgs)} images"
        )

    name_of_id = {
        int(k): v for k, v in json.loads(NAMES_FILE.read_text(encoding="utf-8")).items()
    }

    chosen: dict[str, list[Path]] = {}
    for class_id, folder_name in FLOWER_CLASSES:
        if class_id not in name_of_id:
            raise KeyError(f"Class id {class_id} missing from {NAMES_FILE.name}")
        if name_of_id[class_id] != folder_name:
            raise ValueError(
                f"Config says id {class_id} = '{folder_name}' but the mapping "
                f"file says '{name_of_id[class_id]}' - check config.py"
            )
        paths = [p for p, lab in zip(jpgs, labels) if lab == class_id]
        if not paths:
            raise FileNotFoundError(f"No images found for class {class_id}")
        chosen[folder_name] = paths
    return chosen


def stratified_split(paths_by_class: dict[str, list[Path]]) -> dict[str, list[tuple[str, Path]]]:
    """Split each class into train/val/test keeping the 70/15/15 ratio
    identical across all classes (stratified).

    Returns {split: [(class_name, path), ...]} so the copy step can place
    each image under prepared/<split>/<class_name>/.
    """
    rnd = random.Random(SEED)
    tr: list[tuple[str, Path]] = []
    va: list[tuple[str, Path]] = []
    te: list[tuple[str, Path]] = []
    for name, paths in paths_by_class.items():
        paths = list(paths)
        rnd.shuffle(paths)
        n = len(paths)
        n_tr = round(n * SPLIT_RATIOS["train"])
        n_va = round(n * SPLIT_RATIOS["val"])
        tr += [(name, p) for p in paths[:n_tr]]
        va += [(name, p) for p in paths[n_tr:n_tr + n_va]]
        te += [(name, p) for p in paths[n_tr + n_va:]]
    return {"train": tr, "val": va, "test": te}


def main() -> None:
    unpack_if_needed()

    print("[2/5] Collecting chosen classes:")
    imgs = collect_class_images()
    for name, paths in imgs.items():
        print(f"        {name:<24} : {len(paths)} images")

    splits = stratified_split(imgs)
    print("[3/5] Copying images into prepared/<split>/<class>/ ...")
    for split, entries in splits.items():
        dest = PREPARED / split
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        for class_name, src in entries:
            class_dir = dest / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            dst = class_dir / src.name
            shutil.copy2(src, dst)          # copy, never move the original

    print("[4/5] Saving class names ...")
    # Alphabetical order == the order PyTorch ImageFolder assigns model
    # indices at training time (train.py's build_loaders uses
    # ds["train"].classes). Keeping them identical means any consumer of
    # this file (the app, scripts) can index predictions directly.
    class_names = sorted(imgs.keys())
    with open(CLASS_NAMES_FILE, "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)

    print("[5/5] Saving dataset stats ...")
    meta = {
        "source": "Oxford Flowers 102 - https://www.robots.ox.ac.uk/~vgg/data/flowers/",
        "layout": "flat data/jpg + imagelabels.mat (labels align with sorted image names)",
        "n_classes": len(class_names),
        "class_names": class_names,
        "split_ratios": SPLIT_RATIOS,
        "seed": SEED,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "per_class": {name: len(p) for name, p in imgs.items()},
    }
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\nSplit summary:")
    for k, v in meta["split_counts"].items():
        print(f"        {k:<6} : {v} images")
    print("\nDone.")


if __name__ == "__main__":
    main()
