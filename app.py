from pathlib import Path
import joblib
import numpy as np
from PIL import Image
import streamlit as st
import torch

from train import CLASSES, MODEL_PATH, extract_features, get_extractor, train_and_save

BIN_STYLE = {
    "wet": ("🟩 Green Bin", "#16a34a", "#dcfce7", "Wet waste: food scraps, peels, compostables"),
    "dry": ("🟦 Blue Bin", "#2563eb", "#dbeafe", "Dry waste: paper, cardboard, cloth"),
    "recyclable": ("🟨 Yellow Bin", "#ca8a04", "#fef9c3", "Recyclable waste: plastics, metal cans, glass"),
}

st.set_page_config(page_title="Group 13 — Household Waste Sorter", page_icon="♻️")
st.title("Household Waste Sorter (Group 13)")
st.caption("Simulated/educational MobileNetV2 + Logistic Regression demo. Verify uncertain items with the ward guide.")

@st.cache_resource
def load_vision_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor, preprocess = get_extractor(device)
    return extractor, preprocess, device

def load_or_train_classifier():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    with st.spinner("Training model from dataset photos (first run only)..."):
        return train_and_save()

col_a, col_b = st.columns([1, 1])
with col_a:
    if st.button("Retrain from dataset"):
        if MODEL_PATH.exists():
            MODEL_PATH.unlink()
        st.cache_data.clear()

try:
    bundle = load_or_train_classifier()
except Exception as e:
    st.error(str(e))
    st.stop()

with col_b:
    st.metric("Holdout Test Accuracy", f"{bundle['test_accuracy']:.0%}")

uploaded = st.file_uploader("Upload a waste photo (no people/faces)", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    extractor, preprocess, device = load_vision_model()
    feats = extract_features([image], extractor, preprocess, device)
    probs = bundle["clf"].predict_proba(feats)[0]

    best_idx = int(np.argmax(probs))
    best_prob = float(probs[best_idx])
    best_class = CLASSES[best_idx]

    if best_prob < 0.60:
        st.markdown(
            """
            <div style="padding:16px;border-radius:10px;border:2px solid #6b7280;background:#f3f4f6;color:#111827;">
                <strong>Not sure, please check the ward guide</strong><br/>
                Highest confidence was below 0.60.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        label, border, bg, desc = BIN_STYLE[best_class]
        st.markdown(
            f"""
            <div style="padding:16px;border-radius:10px;border:3px solid {border};background:{bg};color:#111827;">
                <h3 style="margin:0;">{label} — {best_class.upper()} ({best_prob:.0%})</h3>
                <p style="margin:6px 0 0 0;">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Class probabilities")
    st.bar_chart({c: float(p) for c, p in zip(CLASSES, probs)})
