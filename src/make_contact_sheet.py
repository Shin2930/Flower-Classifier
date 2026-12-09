"""make_contact_sheet.py - one sample image per class_id in a grid.

Used to visually identify the 10 classes to select. Writes
output/contact_sheet.png. Read it to pick class_ids.
"""
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = Path(__file__).resolve().parents[1] / "output"
OUT.mkdir(exist_ok=True)

m = sio.loadmat(str(DATA / "imagelabels.mat"))
labels = np.asarray(m["labels"].ravel())
jpg = sorted((DATA / "jpg").glob("image_*.jpg"))
assert len(labels) == len(jpg), (len(labels), len(jpg))

# first image for each class_id (1..102)
sample = {}
for idx, lab in enumerate(labels):
    lab = int(lab)
    if lab not in sample:
        sample[lab] = jpg[idx]

n = len(sample)
cols = 11
rows = (n + cols - 1) // cols
fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.6))
axes = np.atleast_2d(axes)
for k, (cid, p) in enumerate(sorted(sample.items())):
    r, c = divmod(k, cols)
    img = Image.open(p).convert("RGB").resize((96, 96))
    axes[r, c].imshow(img)
    axes[r, c].set_title(f"#{cid}", fontsize=7)
    axes[r, c].axis("off")
for ax in axes.ravel()[k + 1:]:
    ax.axis("off")
plt.suptitle("Oxford Flowers 102 - one sample per class_id (select 10)")
plt.tight_layout()
plt.savefig(OUT / "contact_sheet.png", dpi=110)
print("saved", OUT / "contact_sheet.png", "| classes:", n)
