"""Export trained .pt checkpoint -> ONNX (CPU) + optional INT8 quantisation."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from emergen.model import build_model


def export(checkpoint: str, out: str = "artifacts/emergen.onnx", opset: int = 17, quantize: bool = False):
    blob = torch.load(checkpoint, map_location="cpu")
    labels = blob.get("labels", [])
    img_size = int(blob.get("img_size", 224))
    model = build_model(num_classes=len(labels) or 4, pretrained=False,
                        model_name=blob.get("model_name", "mobilenet_v3_small"))
    model.load_state_dict(blob["model_state"])
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size)
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    # NOTE: dynamo=False selects the legacy TorchScript-based exporter, which
    # reliably serialises MobileNet weights (the dynamo default produced an
    # under-weight file for this architecture in torch 2.x).
    torch.onnx.export(
        model, dummy, str(out_p),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset, do_constant_folding=True, dynamo=False,
    )
    print(f"[export] wrote {out_p} ({out_p.stat().st_size / 1e6:.2f} MB)")
    # Smoke-check with onnxruntime.
    try:
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_p), providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        logits = sess.run(None, {name: dummy.numpy()})[0]
        print(f"[export] onnxruntime OK, logits shape={logits.shape}")
    except ImportError:
        print("[export] onnxruntime not installed — skipping runtime check (pip install onnxruntime).")
    if quantize:
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType

            q = out_p.with_name(out_p.stem + "_int8.onnx")
            quantize_dynamic(str(out_p), str(q), weight_type=QuantType.QInt8)
            print(f"[export] INT8 model -> {q} ({q.stat().st_size / 1e6:.2f} MB)")
        except Exception as e:
            print(f"[export] quantisation failed: {e}")
    return str(out_p)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="artifacts/emergen_best.pt")
    p.add_argument("--out", default="artifacts/emergen.onnx")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--quantize", action="store_true")
    a = p.parse_args()
    export(a.checkpoint, a.out, a.opset, a.quantize)
