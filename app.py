import time
import joblib
import numpy as np
from PIL import Image
import streamlit as st
import torch

from train import CLASSES, MODEL_PATH, extract_features, get_extractor, train_and_save

# --- Waste Bin Configuration (matches your train.py classes) ---
BIN_STYLE = {
    "wet": {
        "bin": "Green Bin",
        "icon": "🌿",
        "label": "Wet Waste",
        "color": "#16a34a",
        "bg": "#dcfce7",
        "desc": "Food scraps, fruit/vegetable peels, tea leaves, and compostables.",
        "tip": "Drain excess liquid before placing in the Green Bin.",
    },
    "dry": {
        "bin": "Blue Bin",
        "icon": "📦",
        "label": "Dry Waste",
        "color": "#2563eb",
        "bg": "#dbeafe",
        "desc": "Paper, cardboard, cloth, packaging, and non-wet household items.",
        "tip": "Keep clean and dry. Flatten cardboard boxes before discarding.",
    },
    "recyclable": {
        "bin": "Yellow Bin",
        "icon": "♻️",
        "label": "Recyclable Waste",
        "color": "#ca8a04",
        "bg": "#fef9c3",
        "desc": "Plastic bottles, metal cans, glass jars, and clean containers.",
        "tip": "Empty and rinse containers before placing in the Yellow Bin.",
    },
}

# --- Page Config ---
st.set_page_config(
    page_title="Group 13 — Household Waste Sorter",
    page_icon="♻️",
    layout="wide",
)

# --- Custom Styling (Matches Dashboard Mockup) ---
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F4F7F6;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    /* Style native st.container(border=True) as clean white cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB !important;
        border-radius: 16px !important;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }

    /* Top Header Bar */
    .top-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 16px;
        padding: 1rem 1.4rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .brand-title {
        font-size: 1.35rem;
        font-weight: 800;
        color: #111827;
        margin: 0;
    }
    .brand-badge {
        display: inline-block;
        background: #ECFDF5;
        color: #047857;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        letter-spacing: 0.04em;
        margin-top: 0.2rem;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: #ECFDF5;
        border: 1px solid #A7F3D0;
        color: #065F46;
        font-size: 0.84rem;
        font-weight: 600;
        padding: 0.45rem 0.95rem;
        border-radius: 999px;
    }
    .status-dot {
        width: 9px;
        height: 9px;
        background: #10B981;
        border-radius: 50%;
        display: inline-block;
    }

    /* Metric & Spec Styling */
    .kpi-value {
        font-size: 2.6rem;
        font-weight: 800;
        color: #111827;
        line-height: 1.1;
        margin: 0.25rem 0;
    }
    .kpi-sub {
        font-size: 0.85rem;
        color: #6B7280;
    }
    .spec-row {
        display: flex;
        justify-content: space-between;
        padding: 0.42rem 0;
        border-bottom: 1px solid #F3F4F6;
        font-size: 0.9rem;
    }
    .spec-row:last-child {
        border-bottom: none;
    }
    .spec-key {
        color: #6B7280;
    }
    .spec-val {
        font-weight: 700;
        color: #111827;
    }

    /* Ward Pills */
    .ward-pill {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 0.55rem 0.8rem;
        border-radius: 10px;
        font-size: 0.88rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }

    /* Verdict Banner */
    .verdict-box {
        text-align: center;
        padding: 1.35rem 1rem;
        border-radius: 14px;
        margin-bottom: 0.9rem;
    }
    .verdict-title {
        font-size: 1.65rem;
        font-weight: 800;
        margin: 0;
    }
    .verdict-conf {
        font-size: 0.95rem;
        font-weight: 600;
        margin-top: 0.25rem;
        opacity: 0.9;
    }
    .disposal-box {
        padding: 0.9rem 1rem;
        border-radius: 12px;
        background: #F9FAFB;
        border: 1px solid #E5E7EB;
        font-size: 0.9rem;
        color: #1F2937;
        margin-bottom: 1rem;
    }

    /* Custom Probability Bars */
    .prob-row {
        margin-bottom: 0.75rem;
    }
    .prob-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.9rem;
        font-weight: 600;
        color: #1F2937;
        margin-bottom: 0.25rem;
    }
    .prob-track {
        width: 100%;
        height: 9px;
        background: #E5E7EB;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* Primary Button */
    div.stButton > button[kind="primary"] {
        background-color: #10B981;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.6rem 1rem;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #059669;
    }

    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Model Loading ---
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


try:
    bundle = load_or_train_classifier()
except Exception as e:
    st.error(str(e))
    st.stop()

if "last_inference_ms" not in st.session_state:
    st.session_state.last_inference_ms = None

device_name = "CUDA GPU" if torch.cuda.is_available() else "CPU"
num_samples = bundle.get("num_samples", "N/A")
test_acc = bundle["test_accuracy"]

# --- Top Navigation Header ---
st.markdown(
    """
    <div class="top-bar">
        <div>
            <div class="brand-title">♻️ Household Waste Sorter</div>
            <div class="brand-badge">GROUP 13 • EDUCATIONAL DEMO</div>
        </div>
        <div class="status-pill">
            <span class="status-dot"></span>
            Model Active: MobileNetV2 + Logistic Regression
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Navigation Tabs ---
tab_dashboard, tab_perf, tab_guide = st.tabs(
    ["🗂️ Sorter Dashboard", "📊 Model Performance", "🗺️ Ward Guide"]
)

# =========================================================
# TAB 1: SORTER DASHBOARD (3-Column Layout)
# =========================================================
with tab_dashboard:
    col_left, col_mid, col_right = st.columns([0.95, 1.35, 1.2], gap="large")

    # --- LEFT COLUMN: KPI, Retrain, Specs, Quick Guide ---
    with col_left:
        with st.container(border=True):
            st.markdown("**Model Performance**")
            st.markdown(
                f"""
                <div class="kpi-value">{test_acc:.0%}</div>
                <div class="kpi-sub">Holdout Test Accuracy</div>
                <div class="kpi-sub" style="margin-top:0.5rem;">
                    Based on <strong>{num_samples}</strong> dataset images
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            if st.button("🔄 Retrain from Dataset", type="primary", use_container_width=True):
                if MODEL_PATH.exists():
                    MODEL_PATH.unlink()
                st.cache_data.clear()
                st.rerun()
            st.caption("Re-extracts MobileNetV2 embeddings and refits Logistic Regression.")

        with st.container(border=True):
            st.markdown("**Model Specifications**")
            inf_display = (
                f"~{st.session_state.last_inference_ms:.0f} ms"
                if st.session_state.last_inference_ms is not None
                else "Ready"
            )
            st.markdown(
                f"""
                <div class="spec-row"><span class="spec-key">Feature Extractor</span><span class="spec-val">MobileNetV2</span></div>
                <div class="spec-row"><span class="spec-key">Classifier</span><span class="spec-val">Logistic Regression</span></div>
                <div class="spec-row"><span class="spec-key">Device</span><span class="spec-val">{device_name}</span></div>
                <div class="spec-row"><span class="spec-key">Inference</span><span class="spec-val">{inf_display}</span></div>
                """,
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown("**Quick Ward Guide**")
            for cls_key in CLASSES:
                info = BIN_STYLE[cls_key]
                st.markdown(
                    f"""
                    <div class="ward-pill" style="background:{info['bg']}; color:{info['color']};">
                        <span>{info['icon']}</span>
                        <span>{info['label']} ({info['bin']})</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # --- MIDDLE COLUMN: Upload & Image Preview ---
    with col_mid:
        with st.container(border=True):
            st.markdown("### Upload Waste Photo")
            st.caption(
                "Simulated/educational MobileNetV2 + Logistic Regression demo. "
                "Please avoid uploading photos with people or faces."
            )

            input_mode = st.radio(
                "Input method",
                ["Upload Image", "Use Camera"],
                horizontal=True,
                label_visibility="collapsed",
            )

            uploaded = None
            if input_mode == "Upload Image":
                uploaded = st.file_uploader(
                    "Drag & drop image here or click to browse",
                    type=["jpg", "jpeg", "png", "webp"],
                )
            else:
                uploaded = st.camera_input("Take a photo of the waste item")

            image = None
            if uploaded is not None:
                image = Image.open(uploaded).convert("RGB")
                st.image(image, caption="Selected Waste Item", use_container_width=True)
            else:
                st.info("Upload a JPG, PNG, or WEBP photo to run classification.")

    # --- RIGHT COLUMN: Analysis & Sorting Verdict ---
    with col_right:
        with st.container(border=True):
            st.markdown("### Analysis & Sorting Verdict")

            if image is not None:
                with st.spinner("Analyzing item..."):
                    t0 = time.perf_counter()
                    extractor, preprocess, device = load_vision_model()
                    feats = extract_features([image], extractor, preprocess, device)
                    probs = bundle["clf"].predict_proba(feats)[0]
                    st.session_state.last_inference_ms = (time.perf_counter() - t0) * 1000

                best_idx = int(np.argmax(probs))
                best_prob = float(probs[best_idx])
                best_class = CLASSES[best_idx]

                if best_prob < 0.60:
                    st.markdown(
                        f"""
                        <div class="verdict-box" style="background:#F3F4F6; border:2px solid #9CA3AF; color:#1F2937;">
                            <div class="verdict-title">⚠️ Uncertain Item</div>
                            <div class="verdict-conf">Highest confidence: {best_prob:.1%} (below 60% threshold)</div>
                        </div>
                        <div class="disposal-box">
                            <strong>Action:</strong> Not sure — please verify this item with your local ward guide before disposal.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    style = BIN_STYLE[best_class]
                    st.markdown(
                        f"""
                        <div class="verdict-box" style="background:{style['bg']}; border:2px solid {style['color']}; color:{style['color']};">
                            <div class="verdict-title">{style['icon']} {style['label']}</div>
                            <div class="verdict-conf">{best_prob:.1%} Confidence • {style['bin']}</div>
                        </div>
                        <div class="disposal-box">
                            <strong>Disposal ({style['bin']}):</strong> {style['tip']}<br/>
                            <span style="color:#6B7280; font-size:0.85rem;">{style['desc']}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown("**Class Probabilities**")
                order = np.argsort(probs)[::-1]
                for idx in order:
                    cls_name = CLASSES[idx]
                    prob_val = float(probs[idx])
                    style = BIN_STYLE[cls_name]
                    st.markdown(
                        f"""
                        <div class="prob-row">
                            <div class="prob-header">
                                <span>{style['icon']} {style['label']} ({style['bin']})</span>
                                <span>{prob_val:.1%}</span>
                            </div>
                            <div class="prob-track">
                                <div class="prob-fill" style="width:{prob_val * 100:.1f}%; background:{style['color']};"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    """
                    <div style="text-align:center; padding: 4.5rem 1rem; color:#6B7280;">
                        <div style="font-size:3rem;">♻️</div>
                        <p style="font-weight:600; color:#374151; margin-top:0.5rem;">
                            Waiting for a waste photo
                        </p>
                        <p style="font-size:0.88rem;">
                            Upload or capture an image on the left to see the predicted bin and class probabilities.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# =========================================================
# TAB 2: MODEL PERFORMANCE (Confusion Matrix & Metrics)
# =========================================================
with tab_perf:
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with st.container(border=True):
            st.metric("Holdout Test Accuracy", f"{test_acc:.1%}")
    with c2:
        with st.container(border=True):
            st.metric("Total Dataset Images", f"{num_samples}")
    with c3:
        with st.container(border=True):
            st.metric("Target Classes", len(CLASSES))

    cm = bundle.get("confusion_matrix")
    if cm is not None:
        with st.container(border=True):
            st.markdown("### Holdout Confusion Matrix")
            st.caption("Rows = True Label • Columns = Predicted Label")

            headers = "".join(f"<th style='padding:10px; text-align:center; background:#F9FAFB;'>Pred: {c.title()}</th>" for c in CLASSES)
            rows_html = ""
            for i, cls_name in enumerate(CLASSES):
                cells = ""
                for j, val in enumerate(cm[i]):
                    bg = "#ECFDF5" if i == j else "#FFFFFF"
                    weight = "700" if i == j else "400"
                    cells += f"<td style='padding:10px; text-align:center; background:{bg}; font-weight:{weight}; border:1px solid #E5E7EB;'>{val}</td>"
                rows_html += f"<tr><th style='padding:10px; text-align:left; background:#F9FAFB; border:1px solid #E5E7EB;'>True: {cls_name.title()}</th>{cells}</tr>"

            st.markdown(
                f"""
                <table style="width:100%; border-collapse:collapse; border:1px solid #E5E7EB; border-radius:10px; overflow:hidden;">
                    <thead><tr><th style="padding:10px; background:#F9FAFB; border:1px solid #E5E7EB;"></th>{headers}</tr></thead>
                    <tbody>{rows_html}</tbody>
                </table>
                """,
                unsafe_allow_html=True,
            )

# =========================================================
# TAB 3: WARD GUIDE
# =========================================================
with tab_guide:
    cols = st.columns(3, gap="large")
    for col, cls_key in zip(cols, CLASSES):
        info = BIN_STYLE[cls_key]
        with col:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div style="background:{info['bg']}; color:{info['color']}; padding:0.75rem 1rem; border-radius:10px; font-weight:800; font-size:1.1rem; margin-bottom:0.8rem;">
                        {info['icon']} {info['bin']} — {info['label']}
                    </div>
                    <p style="color:#1F2937; font-size:0.95rem;"><strong>What goes here:</strong><br/>{info['desc']}</p>
                    <p style="color:#4B5563; font-size:0.9rem;"><strong>Best practice:</strong><br/>{info['tip']}</p>
                    """,
                    unsafe_allow_html=True,
                )
