from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.model import AttentionFusionModel


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "glioma_attention_demo.pt"
CLASS_NAMES = ["LGG-like demo class", "GBM-like demo class"]

st.set_page_config(page_title="Glioma Multimodal Fusion", page_icon="🧠", layout="wide")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None, None
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    model = AttentionFusionModel(clinical_dim=5)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint

def preprocess_image(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB").resize((64, 64))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    # Convert HWC to CHW, matching the training pipeline.
    return torch.tensor(arr.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0), image

st.title("Attention-Based Multimodal Fusion")
st.subheader("Histopathological Images + Clinical Data for Glioma Subtype Classification")
st.warning(
    "RESEARCH DEMONSTRATION ONLY: This bundled model is trained on procedurally generated "
    "synthetic data. It is not trained or validated on patient data and must not be used "
    "for diagnosis, treatment decisions, or clinical interpretation."
)

model, checkpoint = load_model()
if model is None:
    st.error("Demo model not found. First run: python train_demo_model.py")
    st.stop()

left, right = st.columns([1.1, 0.9], gap="large")

with left:
    st.markdown("### 1. Histopathology image")
    uploaded = st.file_uploader("Upload an image patch", type=["png", "jpg", "jpeg"])
    if uploaded:
        image_tensor, preview = preprocess_image(uploaded)
        st.image(preview, caption="Uploaded image resized to 64 × 64 for this demo", width=300)
    else:
        image_tensor = None
        st.info("Upload a PNG or JPEG image to continue.")

with right:
    st.markdown("### 2. Clinical and molecular features")
    age = st.slider("Age (years)", 18, 85, 45)
    idh = st.selectbox("IDH mutation status", ["Unknown", "Mutated", "Wild-type"])
    atrx = st.selectbox("ATRX loss status", ["Unknown", "Present", "Absent"])
    mgmt = st.selectbox("MGMT promoter methylation", ["Unknown", "Methylated", "Unmethylated"])
    necrosis = st.slider("Necrosis score (demo input)", 0.0, 1.0, 0.4, 0.05)

def encode_choice(value, positive, negative):
    if value == "Unknown":
        return 0.5
    return 1.0 if value == positive else 0.0

clinical_raw = np.array([[
    float(age),
    encode_choice(idh, "Mutated", "Wild-type"),
    encode_choice(atrx, "Present", "Absent"),
    encode_choice(mgmt, "Methylated", "Unmethylated"),
    float(necrosis),
]], dtype=np.float32)

if st.button("Run multimodal demonstration", type="primary", disabled=(image_tensor is None)):
    mean = np.asarray(checkpoint["clinical_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["clinical_std"], dtype=np.float32)
    clinical_scaled = (clinical_raw - mean) / np.where(std == 0, 1.0, std)

    with torch.no_grad():
        logits, weights = model(image_tensor, torch.tensor(clinical_scaled, dtype=torch.float32))
        probability = torch.sigmoid(logits).item()
        attention = weights.squeeze(0).numpy()

    predicted = int(probability >= 0.5)
    confidence = probability if predicted == 1 else 1 - probability

    st.divider()
    st.markdown("### Demonstration output")
    a, b = st.columns(2)
    a.metric("Predicted demo class", CLASS_NAMES[predicted])
    b.metric("Model score for selected class", f"{confidence*100:.1f}%")
    st.caption("This score is a model output on synthetic training and is not a clinical probability.")

    st.markdown("### Learned modality attention weights")
    c1, c2 = st.columns(2)
    c1.metric("Image modality", f"{attention[0]*100:.1f}%")
    c2.metric("Clinical modality", f"{attention[1]*100:.1f}%")
    st.progress(float(attention[0]), text="Image feature contribution")
    st.progress(float(attention[1]), text="Clinical feature contribution")

    st.markdown("### Interpretation")
    st.write(
        "The CNN encodes the uploaded image and the clinical MLP encodes the structured "
        "features. The attention module generates two normalized modality weights. "
        "The weighted feature representations are combined and passed to the classifier."
    )
    st.info(
        "Because the model was trained on synthetic patterns rather than real histopathology, "
        "the displayed class, score and attention weights are for software demonstration only."
    )

with st.expander("Model pipeline"):
    st.code(
        "Histopathology image -> CNN encoder -> image embedding\n"
        "Clinical variables -> preprocessing -> clinical MLP -> clinical embedding\n"
        "Both embeddings -> attention weights -> weighted fusion -> classifier",
        language="text"
    )

st.caption("Mini Project | TEAMNO314 | Prototype demonstration")
