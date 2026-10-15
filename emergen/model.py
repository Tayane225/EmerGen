"""Model factory — MobileNetV3-Small classifier.

Why MobileNetV3-Small and not YOLO / big CNN / U-Net?
----------------------------------------------------
* YOLO needs bounding-box labels. Public brain-MRI tumour sets ship with
  *image-level* labels (glioma/meningioma/pituitary/notumor), not boxes,
  so YOLO is not trainable without expensive re-annotation.
* A U-Net / segmentation model needs pixel masks — same problem.
* A plain custom CNN trains from scratch and scores ~10 pts lower than
  transfer learning on only ~5k images.
* MobileNetV3-Small (ImageNet-pretrained) gives ~90%+ accuracy on this task,
  is ~2.5M params / ~60 MFLOPs, exports to ~10 MB .pt / ~5 MB ONNX-INT8 and
  runs in ~15 ms on a laptop CPU. Detection/localisation is recovered
  weakly-supervised via Grad-CAM (see gradcam.py) with no box labels needed.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


def build_model(
    num_classes: int = 4,
    pretrained: bool = True,
    dropout: float = 0.2,
    model_name: str = "mobilenet_v3_small",
) -> nn.Module:
    if model_name != "mobilenet_v3_small":
        raise ValueError(f"Unknown model_name={model_name!r}. Only 'mobilenet_v3_small' is supported.")
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[3].in_features  # Linear(1024, 1000) by default
    model.classifier[3] = nn.Linear(in_features, num_classes)
    # Honour dropout setting (classifier[2] is Dropout).
    if isinstance(model.classifier[2], nn.Dropout):
        model.classifier[2].p = dropout
    return model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def freeze_backbone(model: nn.Module, freeze: bool = True) -> None:
    """Optionally freeze feature extractor for a 1-epoch linear-probe warmup."""
    for name, param in model.named_parameters():
        if name.startswith("features."):
            param.requires_grad = not freeze
