"""
config.py - Global configuration for the Image Classification project.

Holds paths, hyperparameters, and the list of flower classes chosen
from the Oxford Flowers 102 dataset. Every other script imports from
this file, so changing a value here applies to the whole pipeline.

Dataset layout on disk (as delivered by Oxford):
    data/jpg/image_00001.jpg ... image_08189.jpg   (8189 flat images)
    data/imagelabels.mat            (matlab var 'labels': 1x8189, class id 1-102
                                     aligned to the SORTED image filenames)
    data/cat_to_name.json           (1-indexed class id -> english class name,
                                     visually verified against the images)
"""
from pathlib import Path

# ---- Paths ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]            # project/ folder
DATA = ROOT / "data"
RAW_TGZ = DATA / "102flowers.tgz"                     # raw archive from the web
IMG_DIR = DATA / "jpg"                                # flat folder of 8189 jpgs
LABELS_FILE = DATA / "imagelabels.mat"                # label per image (id 1-102)
NAMES_FILE = DATA / "cat_to_name.json"                # class id -> class name
PREPARED = DATA / "prepared"                          # train/ val/ test/ folders
CLASS_NAMES_FILE = DATA / "class_names.json"          # class list (model order)
META_FILE = DATA / "dataset_meta.json"                # dataset statistics
MODELS_DIR = ROOT / "models"                          # saved model weights (.pth)
OUTPUT_DIR = ROOT / "output"                          # plots, csv, comparison

for p in (PREPARED, MODELS_DIR, OUTPUT_DIR):
    p.mkdir(parents=True, exist_ok=True)

# ---- Experiment settings ---------------------------------------------------
SEED = 42                 # fixed seed -> reproducible splits
IMG_SIZE = 224            # model input size (matches MobileNetV2)
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

# ---- Flower classes selected from Oxford 102 (>= 5 required, we use 10) -----
# (class_id, folder_name) - ids are the Oxford label ids from imagelabels.mat;
# folder_name is what the prepared/ subfolders are called.
# Picked for visually distinct shapes/colors so classes are learnable,
# and each was visually verified against its real images.
FLOWER_CLASSES: list[tuple[int, str]] = [
    (1, "pink primrose"),        # pink five-petal primrose
    (10, "globe thistle"),       # purple globe-shaped thistle
    (15, "yellow iris"),         # bright yellow iris
    (19, "balloon flower"),      # balloon-shaped purple buds
    (30, "sweet william"),       # dense pink/white flower clusters
    (40, "lenten rose"),         # pale anemone-like yellowish bell
    (50, "common dandelion"),    # yellow dandelion
    (60, "pink-yellow dahlia"),  # large pink-and-yellow dahlia
    (70, "tree poppy"),          # pale yellow/white poppy
    (102, "blackberry lily"),    # orange-red lily (blackberry lily)
]
