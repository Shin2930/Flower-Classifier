"""
train.py - Step 4: Model Development & Experimentation.

Trains one model (chosen via --model) on the prepared dataset and keeps
the weights of the checkpoint with the best validation accuracy.

Run:
    python src/train.py --model baseline     # our own BaselineCNN
    python src/train.py --model mobilenet    # MobileNetV2 transfer learning

Outputs:
    models/<model>_best.pth   - best weights (by val accuracy)
    output/train_<model>.json - per-epoch history
    output/train_<model>.png  - training curve plot
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import PREPARED, IMG_SIZE, MODELS_DIR, OUTPUT_DIR
from models import BaselineCNN, MobileNetV2Transfer


def build_loaders(batch_size: int):
    """Return (train_loader, val_loader, test_loader, class_names).

    class_names follow the exact order PyTorch's ImageFolder uses
    (alphabetical folder order), so indices always match names.
    """
    from torchvision import datasets, transforms

    # ImageNet mean/std normalisation - a good default for both the
    # from-scratch CNN and the ImageNet-pretrained backbone.
    norm = transforms.Normalize([0.485, 0.456, 0.406],
                                [0.229, 0.224, 0.225])
    base = [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        norm,
    ]
    # Data augmentation is applied ONLY on the training split.
    tr_aug = [
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
    ]
    t_train = transforms.Compose(base + tr_aug)
    t_eval = transforms.Compose(base)

    ds = {
        s: datasets.ImageFolder(str(PREPARED / s), transform=tf)
        for s, tf in (("train", t_train), ("val", t_eval), ("test", t_eval))
    }
    class_names = list(ds["train"].classes)
    return (
        DataLoader(ds["train"], batch_size=batch_size, shuffle=True, num_workers=0),
        DataLoader(ds["val"],   batch_size=batch_size, shuffle=False, num_workers=0),
        DataLoader(ds["test"],  batch_size=batch_size, shuffle=False, num_workers=0),
        class_names,
    )


def device() -> torch.device:
    d = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {d}")
    return d


def run_epoch(model, loader, criterion, optimizer=None, is_train=True):
    """One pass over a loader. Returns (avg_loss, accuracy)."""
    model.train(is_train)
    total_loss, total, correct = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x, y = x.to(device()), y.to(device())
            out = model(x)
            loss = criterion(out, y)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    return total_loss / total, correct / total


def train(args: argparse.Namespace) -> None:
    model_name = args.model
    train_loader, val_loader, _, class_names = build_loaders(args.batch_size)
    n_classes = len(class_names)
    print(f"[model] {model_name} | n_classes={n_classes}")

    model = (BaselineCNN(n_classes) if model_name == "baseline"
             else MobileNetV2Transfer(n_classes)).to(device())
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] trainable parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    history = {"epoch": [], "tr_loss": [], "tr_acc": [], "val_acc": []}

    for ep in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion,
                                    optimizer, is_train=True)
        _, val_acc = run_epoch(model, val_loader, criterion,
                               is_train=False)
        scheduler.step()

        history["epoch"].append(ep)
        history["tr_loss"].append(tr_loss)
        history["tr_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)
        print(f"  ep {ep:3d}/{args.epochs}  loss={tr_loss:.4f}  "
              f"tr_acc={tr_acc:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODELS_DIR / f"{model_name}_best.pth")

    # save history + plot
    json.dump({"best_val_acc": best_val_acc, **history},
              open(OUTPUT_DIR / f"train_{model_name}.json", "w"), indent=2)

    plt.figure(figsize=(9, 4))
    plt.plot(history["epoch"], history["tr_loss"], label="train loss")
    plt.plot(history["epoch"], history["tr_acc"], label="train acc")
    plt.plot(history["epoch"], history["val_acc"], label="val acc")
    plt.xlabel("epoch"); plt.ylabel("loss / accuracy")
    plt.title(f"{model_name} - training curve "
              f"(best val_acc={best_val_acc:.4f})")
    plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"train_{model_name}.png", dpi=120)
    plt.close()
    print(f"\n[done] best val_acc={best_val_acc:.4f}  -> "
          f"{MODELS_DIR / (model_name + '_best.pth')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["baseline", "mobilenet"],
                    default="baseline")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    train(args)
