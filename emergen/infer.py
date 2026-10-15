"""CPU-first inference: classify + Grad-CAM localise + justify. Works with .pt or .onnx."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from emergen.config import IMAGENET_MEAN, IMAGENET_STD, load_labels
from emergen.gradcam import GradCAM, cam_to_bbox, default_target_layer, overlay_cam_on_image
from emergen.justify import build_justification
from emergen.model import build_model

try:
    from torchvision import transforms as T
except Exception:  # pragma: no cover
    T = None


def _preprocess(img_size: int = 224):
    import torchvision.transforms as Tv

    return Tv.Compose(
        [
            Tv.Resize((img_size, img_size)),
            Tv.ToTensor(),
            Tv.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class EmerGenPredictor:
    def __init__(
        self,
        checkpoint: str | Path,
        labels: list[str] | None = None,
        img_size: int = 224,
        device: str = "cpu",
    ):
        ckpt = Path(checkpoint)
        if ckpt.suffix == ".onnx":
            raise ValueError("Use EmerGenOnnxPredictor for .onnx files (see below).")
        blob = torch.load(str(ckpt), map_location="cpu")
        labels = labels or blob.get("labels") or load_labels("labels.json")
        img_size = int(blob.get("img_size", img_size))
        self.labels = list(labels)
        self.img_size = img_size
        self.device = torch.device(device)
        self.model = build_model(
            num_classes=len(self.labels),
            pretrained=False,
            model_name=blob.get("model_name", "mobilenet_v3_small"),
        )
        self.model.load_state_dict(blob["model_state"])
        self.model.to(self.device).eval()
        self.tf = _preprocess(img_size)

    @torch.no_grad()
    def _probs(self, tensor: torch.Tensor) -> list[float]:
        logits = self.model(tensor.to(self.device))
        return torch.softmax(logits, dim=1)[0].cpu().tolist()

    def predict(self, image: Image.Image | str | Path, make_overlay: bool = True) -> dict:
        if not isinstance(image, Image.Image):
            image = Image.open(image).convert("RGB")
        rgb_small = np.asarray(image.convert("RGB").resize((self.img_size, self.img_size)))
        tensor = self.tf(image.convert("RGB")).unsqueeze(0)

        probs = self._probs(tensor)

        # Grad-CAM needs grads -> outside no_grad.
        cam_layer = default_target_layer(self.model)
        explainer = GradCAM(self.model, cam_layer)
        try:
            cam, cls_used = explainer.generate(tensor, int(np.argmax(probs)))
        finally:
            explainer.close()
        import cv2

        cam_full = cv2.resize(cam, (image.width, image.height))
        bbox = cam_to_bbox(cam_full, thresh_ratio=0.5)
        focal = float((cam_full > 0.5 * (cam_full.max() + 1e-9)).mean()) if cam_full.max() > 0 else 0.0
        just = build_justification(probs, self.labels, bbox, focal_score=focal)

        overlay = None
        if make_overlay:
            overlay = overlay_cam_on_image(np.asarray(image.convert("RGB")), cam_full)

        return {
            "labels": self.labels,
            "probs": {self.labels[i]: round(float(probs[i]), 4) for i in range(len(self.labels))},
            "predicted": self.labels[int(np.argmax(probs))],
            "justification": just,
            "bbox": bbox,
            "focal_score": round(focal, 4),
            "cam": cam_full,          # float32 HxW in [0,1] (original image size)
            "overlay": overlay,       # uint8 RGB or None
        }


class EmerGenOnnxPredictor:
    """ONNX Runtime backend — fastest CPU path (~2x PyTorch)."""

    def __init__(self, onnx_path: str | Path, labels: list[str] | None = None, img_size: int = 224):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.labels = list(labels or load_labels("labels.json"))
        self.img_size = img_size
        self.tf = _preprocess(img_size)

    def predict(self, image: Image.Image | str | Path) -> dict:
        import numpy as np

        if not isinstance(image, Image.Image):
            image = Image.open(image).convert("RGB")
        t = self.tf(image.convert("RGB")).unsqueeze(0).numpy()
        logits = self.sess.run(None, {self.in_name: t})[0][0]
        e = np.exp(logits - logits.max())
        probs = (e / e.sum()).tolist()
        just = build_justification(probs, self.labels, cam_info=None, focal_score=0.0)
        return {
            "labels": self.labels,
            "probs": {self.labels[i]: round(float(probs[i]), 4) for i in range(len(self.labels))},
            "predicted": self.labels[int(np.argmax(probs))],
            "justification": just,
            "bbox": None,
            "note": "ONNX fast path has no Grad-CAM; use the .pt predictor for overlays.",
        }


def save_result(result: dict, out_dir: str | Path, stem: str = "result") -> dict[str, str]:
    """Persist overlay + JSON sidecar. Returns paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    serialisable = {k: v for k, v in result.items() if k not in ("cam", "overlay")}
    jp = out / f"{stem}.json"
    jp.write_text(json.dumps(serialisable, indent=2), encoding="utf-8")
    paths["json"] = str(jp)
    if result.get("overlay") is not None:
        Image.fromarray(result["overlay"]).save(out / f"{stem}_overlay.jpg", quality=92)
        paths["overlay"] = str(out / f"{stem}_overlay.jpg")
    return paths
