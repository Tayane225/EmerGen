"""Grad-CAM for MobileNetV3-Small (no extra deps) + CAM -> bbox utilities."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn


class GradCAM:
    """Classic Grad-CAM hooking a conv target layer.

    Usage:
        cam = GradCAM(model, target_layer=model.features[-1])
        heatmap_2d, raw_cam = cam.generate(input_tensor, class_idx)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fh = target_layer.register_forward_hook(self._fwd_hook)

    def _fwd_hook(self, module, inp, out):
        self.activations = out
        out.register_hook(self._bwd_hook)

    def _bwd_hook(self, grad):
        self.gradients = grad

    def generate(self, x: torch.Tensor, class_idx: int | None = None):
        self.model.eval()
        self.activations = None
        self.gradients = None
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        score = logits[:, class_idx].sum()
        self.model.zero_grad(set_to_none=True)
        score.backward(retain_graph=False)

        assert self.activations is not None and self.gradients is not None, (
            "GradCAM hooks did not fire — is target_layer part of the forward pass?"
        )
        acts = self.activations.detach()          # (1, C, h, w)
        grads = self.gradients.detach()           # (1, C, h, w)
        weights = grads.mean(dim=(2, 3), keepdim=True)  # GAP over spatial dims
        cam = (weights * acts).sum(dim=1).squeeze(0)   # (h, w)
        cam = torch.relu(cam)
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        heat = cam.cpu().numpy().astype(np.float32)
        return heat, class_idx

    def close(self):
        self._fh.remove()


def default_target_layer(model: nn.Module) -> nn.Module:
    # Last conv block of MobileNetV3-Small features.
    return model.features[-1]


def overlay_cam_on_image(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a JET heatmap over an RGB uint8 image. cam in [0,1], any size."""
    h, w = rgb.shape[:2]
    cam_rs = cv2.resize(cam, (w, h))
    heat = cv2.applyColorMap(np.uint8(255 * cam_rs), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    blended = np.uint8((1 - alpha) * rgb + alpha * heat)
    # Keep salient region vivid: paste heat only where cam is strong.
    mask = (cam_rs > 0.35)[..., None]
    return np.where(mask, blended, rgb).astype(np.uint8)


def cam_to_bbox(cam: np.ndarray, thresh_ratio: float = 0.5) -> dict | None:
    """Threshold CAM -> single bounding box (weakly-supervised detection).

    Returns None when nothing activates above threshold (typical for 'notumor').
    Coords are normalised 0..1 plus centroid + coverage stats for justifications.
    """
    if cam.max() <= 0:
        return None
    thr = float(cam.max() * thresh_ratio)
    mask = (cam > thr)
    if not mask.any() or float(mask.mean()) < 0.003:
        # No convincing focal hotspot (typical for 'notumor' or diffuse patterns).
        return None
    # Keep only the largest connected component so scattered low-level noise
    # cannot stretch the box across the whole image.
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n > 1:  # component 0 is the background
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (lab == biggest)
    ys, xs = np.where(mask)
    H, W = cam.shape
    x_min, x_max = xs.min() / W, xs.max() / W
    y_min, y_max = ys.min() / H, ys.max() / H
    coverage = float(mask.mean())
    cy, cx = float(ys.mean() / H), float(xs.mean() / W)
    return {
        "x_min": round(float(x_min), 4), "y_min": round(float(y_min), 4),
        "x_max": round(float(x_max), 4), "y_max": round(float(y_max), 4),
        "centroid_x": round(cx, 4), "centroid_y": round(cy, 4),
        "coverage": round(coverage, 4),
        "peak": round(float(cam.max()), 4),
        "location": _location_word(cx, cy),
    }


def _location_word(cx: float, cy: float) -> str:
    horiz = "left" if cx < 0.33 else ("right" if cx > 0.67 else "central")
    vert = "upper" if cy < 0.33 else ("lower" if cy > 0.67 else "middle")
    if horiz == "central" and vert == "middle":
        return "central region"
    return f"{vert}-{horiz} region"
