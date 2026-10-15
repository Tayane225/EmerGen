"""CLI: EmerGen CPU inference on one image or a folder.

Examples (Windows PowerShell):
  python predict.py --image sample.jpg
  python predict.py --image sample.jpg --checkpoint artifacts\\emergen_best.pt --out-dir outputs
  python predict.py --image data\\Testing --batch
  python predict.py --image sample.jpg --onnx artifacts\\emergen_int8.onnx   # fastest CPU path
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EmerGen — tumour classification + justification (CPU).")
    p.add_argument("--image", required=True, help="Image file or folder (with --batch).")
    p.add_argument("--checkpoint", default="artifacts/emergen_best.pt")
    p.add_argument("--onnx", default=None, help="Optional .onnx fast path (no Grad-CAM overlay).")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--batch", action="store_true", help="Treat --image as a folder and predict all images.")
    p.add_argument("--no-overlay", action="store_true")
    return p


def single(path: Path, args) -> dict:
    if args.onnx:
        from emergen.infer import EmerGenOnnxPredictor

        pred = EmerGenOnnxPredictor(args.onnx).predict(path)
        print(f"\n== {path.name} -> {pred['predicted']} ==")
        print(json.dumps(pred["probs"], indent=2))
        print("\nJustification:\n" + pred["justification"]["text"])
        return pred
    from emergen.infer import EmerGenPredictor, save_result

    predictor = single._cache.get(args.checkpoint)  # type: ignore[attr-defined]
    if predictor is None:
        predictor = EmerGenPredictor(args.checkpoint)
        single._cache[args.checkpoint] = predictor  # type: ignore[attr-defined]
    res = predictor.predict(path, make_overlay=not args.no_overlay)
    paths = save_result(res, args.out_dir, stem=path.stem + "_emergen")
    print(f"\n== {path.name} -> {res['predicted']} (conf {res['justification']['confidence']:.2f}) ==")
    print(json.dumps(res["probs"], indent=2))
    if res.get("bbox"):
        print(f"bbox(nomalised): {res['bbox']}")
    else:
        print("bbox: none (no focal hotspot — consistent with no-tumour or diffuse pattern)")
    print("\nJustification:\n" + res["justification"]["text"])
    print(f"\nSaved: {paths}")
    return res


single._cache = {}  # type: ignore[attr-defined]


def main() -> None:
    args = build_parser().parse_args()
    src = Path(args.image)
    if args.batch or (src.exists() and src.is_dir()):
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        files = sorted(f for f in src.rglob("*") if f.suffix.lower() in exts)
        print(f"[EmerGen] {len(files)} images in {src}")
        for f in files:
            try:
                single(f, args)
            except Exception as e:
                print(f"[EmerGen] FAILED {f}: {e}")
    else:
        single(src, args)


if __name__ == "__main__":
    main()
