# 🧠 EmerGen — CPU-Friendly Brain-Tumour Classifier with Justifications

**EmerGen** classifies a brain-MRI slice as **glioma · meningioma · pituitary · no tumour**,
localises the evidence with **Grad-CAM** (weakly-supervised detection, no box labels needed),
and emits a **plain-language justification** for *why* — including why it believes an image is normal.

- **Trains on a FREE Colab (T4) / Kaggle (P100) account** — ~150 MB public dataset, 15 epochs ≈ 15–30 min.
- **Runs on your CPU** — MobileNetV3-Small (~1.5 M params): ~6 ms/image via ONNX, ~10–20 ms via PyTorch. No GPU needed.
- **Justified outputs** — calibrated probabilities + saliency heatmap + bounding box + rule-based explanation text.

> ⚠️ **Research aid only — not a medical device, not a diagnosis.** Always confirm with a qualified radiologist.

---

## 1. Why this architecture?

| Option | Verdict | Reason |
|---|---|---|
| YOLO (detection) | ❌ rejected | Needs bounding-box labels; public MRI sets only have image-level labels. Re-annotation is expensive and YOLO is heavier on CPU. |
| U-Net / segmentation | ❌ rejected | Needs pixel masks — same label problem, plus heavier inference. |
| Custom CNN from scratch | ❌ rejected | ~10 pts lower accuracy than transfer learning on only ~5k training images. |
| **MobileNetV3-Small (ImageNet-pretrained) + Grad-CAM** | ✅ chosen | ~90 %+ accuracy on this task, 1.5 M params, ~6 MB `.pt` / ~6 MB ONNX (INT8 ~1.5 MB). Detection is recovered weakly-supervised: thresholded Grad-CAM → largest connected component → bounding box. No box/mask labels required. |

## 2. Data

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
(Masoud Nickparvar — 7,022 JPGs, 4 classes). Expected layout:

```
data/
  Training/glioma/*.jpg  Training/meningioma/*.jpg  Training/pituitary/*.jpg  Training/notumor/*.jpg
  Testing/<same 4 folders>/*.jpg
```

## 3. Train (free Colab / Kaggle)

**Easiest:** open `notebooks/EmerGen_Train_Colab_Kaggle.ipynb` in Colab or Kaggle and run top-to-bottom.
It handles GPU check → installs → data (Kaggle *Add Input* or `kagglehub`) → trains → evaluates →
exports ONNX → shows a Grad-CAM demo → zips artifacts for download.

Manual equivalent:

```bash
pip install -r requirements.txt
python scripts/download_dataset.py --data-dir data   # needs kaggle.json, or place Training/ Testing/ manually
python -m emergen.train --data-dir data --out-dir artifacts --epochs 15 --batch-size 32
python -m emergen.evaluate --checkpoint artifacts/emergen_best.pt --data-dir data
python -m emergen.export_onnx --checkpoint artifacts/emergen_best.pt --out artifacts/emergen.onnx --quantize
```

Copy `artifacts/emergen_best.pt` (and `emergen_int8.onnx`) to your laptop afterwards.

## 4. Run on your machine (CPU only)

```powershell
pip install -r requirements.txt

# Single image: prediction + heatmap + justification (saved to outputs/)
python predict.py --image my_scan.jpg --checkpoint artifacts\emergen_best.pt --out-dir outputs

# Whole folder:
python predict.py --image path\to\folder --batch --checkpoint artifacts\emergen_best.pt

# Fastest CPU path (ONNX, no heatmap):
python predict.py --image my_scan.jpg --onnx artifacts\emergen_int8.onnx

# Web UI:
streamlit run app_streamlit.py
```

Example output:

```
== my_scan.jpg -> meningioma (conf 0.91) ==
{"glioma": 0.03, "meningioma": 0.91, "pituitary": 0.04, "notumor": 0.02}
bbox(nomalised): {..., 'location': 'upper-left region', ...}

Justification:
The classifier ranks 'meningioma' first with p=0.91, 0.87 ahead of 'pituitary' ...
Grad-CAM localises the decisive evidence to the upper-left region ... a focal
hotspot of the kind produced when a discrete lesion drives the score ...
```

A **no-tumour** verdict instead cites the top-ranked normal class **plus the absence
of a focal hotspot** (diffuse low activation) as its two strands of evidence.

## 5. Project map

```
emergen/
  config.py       labels, hyper-params, ImageNet normalisation
  dataset.py      ImageFolder loaders, train/eval transforms
  model.py        MobileNetV3-Small classifier factory
  train.py        AMP training loop, early stopping, checkpoints  (python -m emergen.train)
  evaluate.py     accuracy, classification report, confusion matrix
  gradcam.py      Grad-CAM, heatmap overlay, CAM -> bbox (largest component)
  justify.py      rule-based justification builder (tumour AND no-tumour cases)
  infer.py        EmerGenPredictor (.pt + Grad-CAM) / EmerGenOnnxPredictor (fast CPU)
  export_onnx.py  .pt -> .onnx (+ INT8), verified numerically (diff ~2e-9) + runtime-checked
scripts/download_dataset.py   kagglehub / opendatasets / manual fallback
notebooks/EmerGen_Train_Colab_Kaggle.ipynb   free-tier training notebook
predict.py        CLI inference   |   app_streamlit.py   web UI
tests/test_smoke.py   CPU smoke test, no dataset needed:  python tests/test_smoke.py
```

## 6. Measured numbers (local CPU, untrained-net sanity run)

- Params: **1,521,956** · `.pt` ≈ 6 MB · `.onnx` ≈ 6.1 MB
- torch↔ONNX max logit diff: **~2e-9** (exact)
- ONNX Runtime CPU latency: **~6.5 ms/image** (i.e. comfortably real-time on CPU)
- Expected trained accuracy on the Kaggle test split: **~90 %+** (run `evaluate` to confirm your run)

## 7. Limitations

- Single-sequence 2D slices only; no 3D/volumetric or multi-sequence reasoning.
- Justifications are *explanations of model behaviour* (scores + saliency), not clinical reasoning.
- Dataset bias (scanner/protocol/hospital) transfers to the model — validate on your own data.
- Low-confidence outputs (certainty = `low`) must go to expert review; the text says so explicitly.
