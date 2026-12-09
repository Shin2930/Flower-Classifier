"""
verify_labels.py - Sanity check that the app's class-name mapping matches
the model's index order.

Loads each saved checkpoint, runs the same preprocessing as app.py over
the TEST set, and prints accuracy plus before/after examples for a few
predicted images under (a) the old class_names.json order and (b) the
ImageFolder alphabetical order (what the models were actually trained
with). Accuracy must reproduce the published numbers (baseline 45%,
mobilenet 84%) - it does either way, because accuracy uses indices,
not names. The before/after examples show the label fix.

Run:
    python src/verify_labels.py
"""
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from config import MODELS_DIR, PREPARED, IMG_SIZE, CLASS_NAMES_FILE
from models import BaselineCNN, MobileNetV2Transfer

T = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_order = sorted(d.name for d in (PREPARED / "train").iterdir()
                         if d.is_dir())
    old_order = json.load(open(CLASS_NAMES_FILE, encoding="utf-8"))
    print(f"[model order] {model_order}")
    print(f"[old json    ] {old_order}")
    print(f"[same order?] {model_order == old_order}\n")

    for key, cls in (("baseline", BaselineCNN), ("mobilenet", MobileNetV2Transfer)):
        m = cls(10)
        m.load_state_dict(torch.load(str(MODELS_DIR / f"{key}_best.pth"),
                                     map_location=dev, weights_only=True))
        m.to(dev).eval()

        n, correct = 0, 0
        examples = []
        for d in sorted((PREPARED / "test").iterdir()):
            for img_path in sorted(d.iterdir()):
                x = T(Image.open(img_path).convert("RGB")).unsqueeze(0).to(dev)
                with torch.no_grad():
                    probs = torch.softmax(m(x), dim=1)[0].cpu()
                idx = int(probs.argmax())
                n += 1
                correct += (idx == model_order.index(d.name))
                if idx != model_order.index(d.name) and len(examples) < 2:
                    examples.append((img_path.name, d.name,
                                     model_order[idx], float(probs[idx])))

        print(f"=== {key} ===  test accuracy: {correct}/{n} "
              f"({correct / n:.1%})")
        for name, true, pred, conf in examples:
            idx = model_order.index(pred)
            print(f"  {name}: true={true}  -> model says index {idx} "
                  f"='{pred}' ({conf:.1%})")
            print(f"      old (buggy) app would show: "
                  f"'{old_order[idx]}'  <-- mismatched name")
        print()


if __name__ == "__main__":
    main()
