"""EmerGen Streamlit app — runs fully on CPU (no GPU needed).

Run:
  streamlit run app_streamlit.py
"""

import io
import json
from pathlib import Path

import streamlit as st
from PIL import Image

st.set_page_config(page_title="EmerGen — Brain Tumour Assistant", layout="wide")

CHECKPOINT_CANDIDATES = [
    "artifacts/emergen_best.pt",
    "artifacts/emergen_last.pt",
]


@st.cache_resource
def load_predictor(ckpt: str):
    from emergen.infer import EmerGenPredictor

    return EmerGenPredictor(ckpt)


def find_checkpoint() -> str | None:
    for c in CHECKPOINT_CANDIDATES:
        if Path(c).exists():
            return c
    return None


st.title("🧠 EmerGen — Tumour / No-Tumour Assistant")
st.caption(
    "MobileNetV3-Small classifier + Grad-CAM localisation + plain-language justification. "
    "Research aid only — not a medical device. Confirm with a radiologist."
)

ckpt = find_checkpoint()
if ckpt is None:
    st.error(
        "No trained checkpoint found (`artifacts/emergen_best.pt`). "
        "Train first: run the Colab/Kaggle notebook or `python -m emergen.train --data-dir data`."
    )
    st.stop()

with st.sidebar:
    st.header("Model")
    st.success(f"Loaded: `{ckpt}`")
    alpha_note = st.slider("Overlay strength (display only)", 0.2, 0.8, 0.45, 0.05)
    st.write("Labels: glioma · meningioma · pituitary · notumor")
    st.warning("⚠️ Research use only — not a diagnosis.")

uploaded = st.file_uploader("Upload a brain-MRI slice (jpg/png)", type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"])
if uploaded is None:
    st.info("Upload an image to get a prediction, heatmap and justification.")
    st.stop()

img = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
predictor = load_predictor(ckpt)
with st.spinner("Analysing on CPU…"):
    res = predictor.predict(img, make_overlay=True)

j = res["justification"]
col1, col2 = st.columns(2)
with col1:
    st.subheader("Input")
    st.image(img, use_container_width=True)
with col2:
    st.subheader("Grad-CAM evidence")
    if res.get("overlay") is not None:
        st.image(res["overlay"], use_container_width=True)
    else:
        st.write("No overlay available.")

verdict_emoji = "✅" if j["is_normal"] else "🔎"
st.markdown(f"## {verdict_emoji} Verdict: **{j['display']}**  (confidence {j['confidence']:.2f}, certainty: {j['certainty']})")

st.markdown("### Class probabilities")
st.bar_chart(res["probs"])

if res.get("bbox"):
    st.markdown(f"**Localisation (normalised bbox):** `{json.dumps(res['bbox'])}`")
else:
    st.markdown("**Localisation:** no focal hotspot above threshold — consistent with a no-tumour read or a diffuse pattern.")

st.markdown("### Why this verdict (justification)")
st.write(j["text"])

with st.expander("Raw JSON"):
    st.json({k: v for k, v in res.items() if k not in ("cam", "overlay")})
