"""Central configuration for EmerGen."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Default task: brain-MRI tumour classification (standard free Kaggle dataset).
# Dataset: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
#   7,022 images, 4 folders: glioma, meningioma, pituitary, notumor
CLASSES = ["glioma", "meningioma", "pituitary", "notumor"]

# Human-friendly display names (used in justifications / UI).
DISPLAY_NAMES = {
    "glioma": "Glioma tumour",
    "meningioma": "Meningioma tumour",
    "pituitary": "Pituitary tumour",
    "notumor": "No tumour detected",
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class EmerGenConfig:
    """All knobs in one place so Colab/Kaggle/local stay in sync."""

    num_classes: int = 4
    labels: list = field(default_factory=lambda: list(CLASSES))
    img_size: int = 224
    model_name: str = "mobilenet_v3_small"  # tiny (~2.5M params), ~15ms CPU
    dropout: float = 0.2
    pretrained: bool = True

    # Training (tuned to fit a FREE Colab T4 / Kaggle P100 session)
    batch_size: int = 32
    epochs: int = 15
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    patience: int = 5  # early stopping
    seed: int = 42
    amp: bool = True  # mixed precision on GPU, ignored on CPU

    # Data layout expected after download:
    #   data/Training/<class>/*.jpg   data/Testing/<class>/*.jpg
    data_dir: str = "data"
    out_dir: str = "artifacts"

    def to_dict(self):
        return asdict(self)


def load_labels(path: str | Path) -> list[str]:
    p = Path(path)
    if not p.exists():
        return list(CLASSES)
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "labels" in data:
        return list(data["labels"])
    if isinstance(data, list):
        return list(data)
    return list(CLASSES)
