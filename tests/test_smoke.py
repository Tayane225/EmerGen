"""CPU smoke test — no dataset needed. Runs an untrained net + Grad-CAM + justification."""

import numpy as np
import torch
from PIL import Image

from emergen.config import CLASSES
from emergen.gradcam import GradCAM, cam_to_bbox, default_target_layer, overlay_cam_on_image
from emergen.infer import EmerGenPredictor
from emergen.justify import build_justification
from emergen.model import build_model, count_parameters


def test_forward_and_gradcam():
    torch.manual_seed(0)
    model = build_model(num_classes=4, pretrained=False)
    total, _ = count_parameters(model)
    assert total < 5_000_000, f"model too big for CPU promise: {total}"
    x = torch.randn(1, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (1, 4), logits.shape
    probs = torch.softmax(logits, dim=1)[0].tolist()

    explainer = GradCAM(model, default_target_layer(model))
    try:
        cam, cls = explainer.generate(x, int(np.argmax(probs)))
    finally:
        explainer.close()
    assert cam.shape[0] > 0 and cam.max() >= 0
    bbox = cam_to_bbox(cam)
    just = build_justification(probs, CLASSES, bbox, focal_score=0.1)
    assert just["verdict"] in CLASSES and len(just["text"]) > 100
    rgb = np.uint8(np.random.rand(224, 224, 3) * 255)
    ov = overlay_cam_on_image(rgb, cam)
    assert ov.shape == rgb.shape
    print(f"[smoke] forward+gradcam OK params={total:,} verdict={just['verdict']}")


def test_save_load_roundtrip(tmp_path=None):
    import tempfile
    from pathlib import Path

    torch.manual_seed(1)
    model = build_model(num_classes=4, pretrained=False)
    d = Path(tempfile.mkdtemp()) if tmp_path is None else Path(tmp_path)
    ckpt = d / "tiny.pt"
    torch.save({"model_state": model.state_dict(), "labels": CLASSES,
                "img_size": 224, "model_name": "mobilenet_v3_small"}, ckpt)
    pred = EmerGenPredictor(str(ckpt))
    img = Image.fromarray(np.uint8(np.random.rand(256, 256, 3) * 255))
    res = pred.predict(img)
    assert res["predicted"] in CLASSES
    assert abs(sum(res["probs"].values()) - 1.0) < 1e-3
    print(f"[smoke] save/load OK -> {res['predicted']} {res['probs']}")


if __name__ == "__main__":
    test_forward_and_gradcam()
    test_save_load_roundtrip()
    print("[smoke] ALL OK")
