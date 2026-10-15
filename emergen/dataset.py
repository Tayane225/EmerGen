"""Datasets & transforms (ImageFolder layout, CPU-safe)."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from emergen.config import IMAGENET_MEAN, IMAGENET_STD


def train_transforms(img_size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transforms(img_size: int = 224):
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def find_data_root(data_dir: str | Path) -> Path:
    """Accept either <data>/ with Training/Testing inside, or the folders directly."""
    root = Path(data_dir)
    if (root / "Training").exists():
        return root
    # Maybe user pointed at Training/ itself or extracted nested folder.
    for cand in [root, *root.glob("*")]:
        if cand.is_dir() and (cand / "Training").exists():
            return cand
    return root


def get_dataloaders(
    data_dir: str | Path,
    img_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 2,
    val_split: float = 0.0,
):
    """Return (train_loader, val_loader, test_loader, class_names).

    Expected layout: data_dir/Training/<class>/* , data_dir/Testing/<class>/*.
    If Testing/ is missing, a stratified val split is carved from Training/.
    """
    root = find_data_root(data_dir)
    train_dir = root / "Training"
    test_dir = root / "Testing"
    if not train_dir.exists():
        raise FileNotFoundError(
            f"Training folder not found under {root.resolve()}. "
            "Expected <data>/Training/<class>/*.jpg — see scripts/download_dataset.py"
        )

    train_ds = datasets.ImageFolder(str(train_dir), transform=train_transforms(img_size))
    class_names = train_ds.classes

    val_loader = None
    if test_dir.exists():
        eval_ds = datasets.ImageFolder(str(test_dir), transform=eval_transforms(img_size))
        # Keep canonical order: enforce same class ordering as train.
        assert eval_ds.classes == class_names, f"Class mismatch: {eval_ds.classes} vs {class_names}"
        val_loader = DataLoader(
            eval_ds, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        )
    elif val_split > 0:
        from torch.utils.data import random_split

        n_val = int(len(train_ds) * val_split)
        n_train = len(train_ds) - n_val
        g = torch.Generator().manual_seed(42)
        train_sub, val_sub = random_split(train_ds, [n_train, n_val], generator=g)
        # val subset must use eval transforms -> wrap via dataset copy
        val_sub.dataset.transform  # noqa: keep reference; transforms differ per split below
        train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=torch.cuda.is_available())
        # Rebuild val with eval transform for correctness
        full_eval = datasets.ImageFolder(str(train_dir), transform=eval_transforms(img_size))
        val_idx = val_sub.indices
        val_ds = torch.utils.data.Subset(full_eval, val_idx)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        train_loader_full = DataLoader(train_sub, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        return train_loader_full, val_loader, None, class_names

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, val_loader, class_names


def load_pil(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")
