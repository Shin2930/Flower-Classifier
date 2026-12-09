"""
evaluate.py - Step 5: Model Evaluation.

Runs the saved best checkpoint on the TEST set (seen by the model only
now) and produces:
    output/eval_<model>.png  - confusion matrix plot
    output/eval_<model>.csv  - every misclassified sample (analysis)
    output/compare.csv       - baseline vs transfer learning comparison

Run:
    python src/evaluate.py --model baseline
    python src/evaluate.py --model mobilenet
"""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_recall_fscore_support,
)

from config import MODELS_DIR, OUTPUT_DIR
from models import BaselineCNN, MobileNetV2Transfer
from train import build_loaders, device


@torch.no_grad()
def predict_all(model, loader):
    """Return (true_labels, probability_matrix) for every sample."""
    model.eval()
    all_true, all_probs = [], []
    for x, y in loader:
        x = x.to(device())
        probs = torch.softmax(model(x), dim=1).cpu().numpy()
        all_true.append(y.numpy())
        all_probs.append(probs)
    return np.concatenate(all_true), np.concatenate(all_probs)


def plot_confusion(labels, preds, class_names, model_name):
    cm = confusion_matrix(labels, preds, labels=range(len(class_names)))
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=9)
    ax.set_title(f"{model_name} - Confusion Matrix (Test Set)")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"eval_{model_name}.png", dpi=120)
    plt.close(fig)
    print(f"[saved] {OUTPUT_DIR / f'eval_{model_name}.png'}")


def save_wrong_csv(y_true, y_pred, probs, class_names, model_name):
    wrong = np.where(y_true != y_pred)[0]
    path = OUTPUT_DIR / f"eval_{model_name}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true_class", "pred_class", "confidence"])
        for i in wrong:
            w.writerow([class_names[y_true[i]], class_names[y_pred[i]],
                        f"{probs[i, y_pred[i]]:.4f}"])
    print(f"[saved] {len(wrong)} misclassified samples -> {path}")


def update_compare(model_name, test_acc, val_acc):
    row = {"model": model_name,
           "test_accuracy": f"{test_acc:.4f}",
           "best_val_acc": f"{val_acc:.4f}" if val_acc is not None else ""}
    cmp_file = OUTPUT_DIR / "compare.csv"
    rows = []
    if cmp_file.exists():
        rows = [r for r in csv.DictReader(open(cmp_file, encoding="utf-8"))
                if r["model"] != model_name]
    rows.append(row)
    with open(cmp_file, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader(); w.writerows(rows)
    print(f"[saved] {cmp_file}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["baseline", "mobilenet"])
    args = ap.parse_args()

    dev = device()
    _, _, test_loader, class_names = build_loaders(batch_size=64)
    n_classes = len(class_names)

    model = (BaselineCNN(n_classes) if args.model == "baseline"
             else MobileNetV2Transfer(n_classes)).to(dev)
    ckpt = MODELS_DIR / f"{args.model}_best.pth"
    model.load_state_dict(torch.load(str(ckpt), map_location=dev,
                                     weights_only=True))

    y_true, probs = predict_all(model, test_loader)
    y_pred = probs.argmax(axis=1)

    acc = accuracy_score(y_true, y_pred)
    _, _, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(n_classes), zero_division=0)

    print(f"\n===== {args.model} (test set, {len(y_true)} images) =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {f1.mean():.4f}")
    print("\n--- classification_report ---")
    print(classification_report(y_true, y_pred,
                                target_names=class_names, zero_division=0))

    plot_confusion(y_true, y_pred, class_names, args.model)
    save_wrong_csv(y_true, y_pred, probs, class_names, args.model)

    hist_file = OUTPUT_DIR / f"train_{args.model}.json"
    val_acc = (json.load(open(hist_file))["best_val_acc"]
               if hist_file.exists() else None)
    update_compare(args.model, acc, val_acc)
    print(f"\n[done] {args.model}: test_acc={acc:.4f}")


if __name__ == "__main__":
    main()
