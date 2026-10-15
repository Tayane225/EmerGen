"""Download the free brain-MRI dataset (Kaggle) into ./data.

Priority order:
  1. kagglehub  (works on Kaggle + Colab with `pip install kagglehub`)
  2. opendatasets
  3. Manual instructions if neither is available / no credentials.

Dataset: masoudnickparvar/brain-tumor-mri-dataset  (~150 MB, 7022 images)
Target layout: data/Training/<glioma|meningioma|pituitary|notumor>/*.jpg
               data/Testing/<...}/*.jpg
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

SLUG = "masoudnickparvar/brain-tumor-mri-dataset"


def _rearrange(root: Path) -> Path:
    """Find Training/ under root (handles nested extraction) and move to data/."""
    if (root / "Training").exists():
        return root
    for cand in root.rglob("Training"):
        if cand.is_dir():
            dest = root / "Training"
            if dest != cand and not dest.exists():
                # Move the whole parent dataset dir contents up if sensible.
                parent = cand.parent
                for item in parent.iterdir():
                    shutil.move(str(item), str(root / item.name))
            return root
    return root


def download(data_dir: str = "data") -> Path:
    out = Path(data_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "Training").exists():
        print(f"[data] already present at {out.resolve()}")
        return out
    tmp = out / "_kaggle_tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    # 1) kagglehub
    try:
        import kagglehub

        print(f"[data] downloading via kagglehub: {SLUG}")
        src = Path(kagglehub.dataset_download(SLUG, path=str(tmp)))
        _rearrange(src)
        for item in src.iterdir():
            dest = out / item.name
            if dest.exists():
                continue
            if item.is_dir():
                shutil.copytree(item, dest)
            else:
                shutil.copy2(item, dest)
        print(f"[data] ready at {out.resolve()}")
        return out
    except Exception as e:
        print(f"[data] kagglehub failed ({e}), trying opendatasets ...")

    # 2) opendatasets (needs ~/.kaggle/kaggle.json)
    try:
        import opendatasets as od

        od.download(f"https://www.kaggle.com/datasets/{SLUG}", data_dir=str(tmp))
        # opendatasets nests one level: find Training and copy up.
        found = None
        for cand in tmp.rglob("Training"):
            found = cand.parent
            break
        if found is None:
            raise RuntimeError("Training/ not found after opendatasets download")
        for item in found.iterdir():
            dest = out / item.name
            if not dest.exists():
                if item.is_dir():
                    shutil.copytree(item, dest)
                else:
                    shutil.copy2(item, dest)
        print(f"[data] ready at {out.resolve()}")
        return out
    except Exception as e:
        raise SystemExit(
            "[data] automatic download failed.\n"
            f"  reason: {e}\n"
            "  Manual fallback:\n"
            "   1. Open https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset\n"
            "   2. Download + unzip, then place Training/ and Testing/ inside ./data/\n"
            "   3. For Kaggle notebooks: press 'Add Input' and search the dataset slug instead.\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    a = p.parse_args()
    download(a.data_dir)
