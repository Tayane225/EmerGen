"""Evaluation: accuracy, per-class report, confusion matrix (saved as CSV/PNG)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from sklearn.metrics import classification_report, confusion_matrix

from emergen.dataset import eval_transforms, find_data_root
from emergen.infer import EmerGenPredictor
from torchvision import datasets
from torch.utils.data import DataLoader


def evaluate(checkpoint: str, data_dir: str = "data", batch_size: int = 64, out_dir: str = "artifacts"):
    from emergen.model import build_model
    from emergen.config import load_labels

    blob = torch.load(checkpoint, map_location="cpu")
    labels = blob.get("labels") or load_labels("labels.json")
    img_size = int(blob.get("img_size", 224))
    root = find_data_root(data_dir)
    test_dir = root / "Testing"
    if not test_dir.exists():
        raise FileNotFoundError(f"No Testing/ folder under {root.resolve()}")

    from torchvision import transforms as _T  # noqa: keep torchvision import local-safe
    ds = datasets.ImageFolder(str(test_dir), transform=eval_transforms(img_size))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = build_model(num_classes=len(labels), pretrained=False)
    model.load_state_dict(blob["model_state"])
    model.eval()

    all_pred, all_true = [], []
    with torch.no_grad():
        for x, y in loader:
            pred = model(x).argmax(1)
            all_pred += pred.tolist()
            all_true += y.tolist()

    # Remap dataset indices -> label names (ImageFolder sorts alphabetically;
    # checkpoint stores the order used in training, which matches here).
    print(classification_report(all_true, all_pred, target_names=ds.classes, digits=4))
    cm = confusion_matrix(all_true, all_pred)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "confusion_matrix.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true/pred"] + ds.classes)
        for i, row in enumerate(cm.tolist()):
            w.writerow([ds.classes[i]] + row)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(ds.classes)))
        ax.set_yticks(range(len(ds.classes)))
        ax.set_xticklabels(ds.classes, rotation=20, ha="right")
        ax.set_yticklabels(ds.classes)
        for i in range(len(ds.classes)):
            for j in range(len(ds.classes)):
                ax.text(j, i, cm[i, j], ha="center", va="center")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        fig.tight_layout()
        fig.savefig(out / "confusion_matrix.png", dpi=150)
        plt.close(fig)
    except Exception as e:  # matplotlib optional
        print(f"[eval] skipping PNG plot ({e})")
    acc = (cm.diagonal().sum() / cm.sum()).item() if hasattr(cm.diagonal().sum(), "item") else float(cm.diagonal().sum() / cm.sum())
    print(f"[eval] accuracy={acc:.4f} -> {out.resolve()}")
    return acc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="artifacts/emergen_best.pt")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out-dir", default="artifacts")
    a = p.parse_args()
    evaluate(a.checkpoint, a.data_dir, a.batch_size, a.out_dir)
