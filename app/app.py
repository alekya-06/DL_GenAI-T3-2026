# Surface-defect dashboard.  Run locally:  streamlit run app/app.py
import io
import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import SegformerConfig, SegformerForSemanticSegmentation

HF_REPO = "alya06/defect-segformer-b2"      # public model repo holding the two final checkpoints
CKPT_NAMES = [                              # the two final SegFormer-b2 models; probabilities are averaged
    "best_segformer_softmax_mit-b2_kaggle_cos20_x2_pairdice.pth",
    "best_segformer_softmax_mit-b2_kaggle_cos20_x2_pairdice_stronger_aug.pth",
]
INPUT_SCALE = 2.0                           # the models were trained at 2x input
MIN_AREA = 50                               # pair-level filter: a defect with fewer pixels is ignored
H, W = 128, 800
NAMES = ["background", "defect_a", "defect_b", "defect_c", "defect_d"]
COLORS = {1: (230, 60, 60), 2: (60, 200, 80), 3: (60, 120, 240), 4: (240, 190, 40)}   # RGB per defect
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner="Downloading model weights (first run only)...")
def get_checkpoint_paths():
    """Use ./weights/ if the file is there (local run), otherwise download from the Hugging Face Hub."""
    paths = []
    for name in CKPT_NAMES:
        local = os.path.join("weights", name)
        paths.append(local if os.path.exists(local) else hf_hub_download(HF_REPO, name))
    return paths


class SegFormerSoftmax(nn.Module):
    def __init__(self, input_scale=2.0):
        super().__init__()
        self.input_scale = input_scale
        # Only the small config file is fetched; the weights come from our own checkpoint.
        cfg = SegformerConfig.from_pretrained(
            "nvidia/mit-b2", num_labels=5,
            id2label=dict(enumerate(NAMES)), label2id={n: i for i, n in enumerate(NAMES)})
        self.model = SegformerForSemanticSegmentation(cfg)

    def forward(self, x):
        out = x.shape[-2:]
        x = F.interpolate(x, scale_factor=self.input_scale, mode="bilinear", align_corners=False)
        return F.interpolate(self.model(pixel_values=x).logits, size=out, mode="bilinear", align_corners=False)


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    models = []
    for p in get_checkpoint_paths():
        m = SegFormerSoftmax(INPUT_SCALE)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck)
        models.append(m.to(device).eval())
    return models


@torch.no_grad()
def predict(img_rgb, models):
    """Average the 5-class softmax of all models (+ horizontal-flip TTA); return the class-id map."""
    x = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float().div(255)
    x = ((x - MEAN) / STD).to(device)
    prob = 0
    for m in models:
        prob = prob + torch.softmax(m(x), 1) + torch.softmax(m(x.flip(-1)), 1).flip(-1)
    ids = prob.argmax(1)[0].cpu().numpy().astype(np.uint8)
    for c in range(1, 5):                              # drop defects smaller than MIN_AREA pixels
        if 0 < (ids == c).sum() < MIN_AREA:
            ids[ids == c] = 0
    return ids


def _erode(m):
    """3x3 binary erosion with plain NumPy (pixels outside the image count as background)."""
    p = np.pad(m, 1, constant_values=False)
    e = m.copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            e &= p[dy:dy + m.shape[0], dx:dx + m.shape[1]]
    return e


def draw(img_rgb, ids, fill=0.25):
    """Tint each defect region and draw a 1 px outline (the mask minus its eroded copy)."""
    out = img_rgb.astype(np.float32)
    for c in range(1, 5):
        m = ids == c
        if not m.any():
            continue
        color = np.array(COLORS[c], dtype=np.float32)
        out[m] = (1 - fill) * out[m] + fill * color
        out[m & ~_erode(m)] = color
    return out.astype(np.uint8)


st.set_page_config(page_title="Surface defect detector", layout="wide")
st.title("Steel-strip surface defect detector")

try:
    models = load_models()
except Exception as e:                                  # download or checkpoint problem
    st.error(f"Could not load the models: {e}")
    st.stop()
st.caption(f"{len(models)} SegFormer-b2 model(s) on {device}; flip averaging on; defects under {MIN_AREA} px ignored.")

up = st.file_uploader("Upload a strip image (800 x 128)", type=["jpg", "jpeg", "png"])
if up:
    img = Image.open(io.BytesIO(up.read())).convert("RGB")
    if img.size != (W, H):
        st.warning(f"Image is {img.size[0]}x{img.size[1]}; resizing to {W}x{H} (the models were trained at this size).")
        img = img.resize((W, H))
    rgb = np.array(img)
    with st.spinner("Running model..."):
        ids = predict(rgb, models)
    found = [c for c in range(1, 5) if (ids == c).any()]

    if found:
        st.error(f"DEFECT PRESENT: {', '.join(NAMES[c].replace('defect_', 'defect ').upper() for c in found)}")
    else:
        st.success("No defect detected")

    a, b = st.columns(2)
    a.image(rgb, caption="Input", use_container_width=True)
    b.image(draw(rgb, ids), caption="Detected defects (outlined)", use_container_width=True)

    st.subheader("Per-defect summary")
    rows = [{"defect": NAMES[c], "present": "yes" if c in found else "no",
             "area (px)": int((ids == c).sum()),
             "share of image (%)": round(100 * (ids == c).sum() / (H * W), 2)} for c in range(1, 5)]
    st.table(rows)
    st.markdown(" ".join(f"<span style='color:rgb{COLORS[c]}'>&#9632; {NAMES[c]}</span>" for c in range(1, 5)),
                unsafe_allow_html=True)