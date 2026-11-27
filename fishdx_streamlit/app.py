"""FishDx - Streamlit demo: foto ikan -> prediksi Healthy / BRD / EUS / BGD."""
import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from model import build_model

APP_DIR = Path(__file__).resolve().parent
CKPT = Path(os.environ.get("FISHDX_CKPT", APP_DIR / "model" / "best.pt"))

IMG_SIZE = 224          # input model
STORE_SIZE = 256        # gambar di-squash ke 256x256, lalu di-resize ke 224x224 saat evaluasi
SHORT_SIDE = 384        # cache gambar dengan sisi terpendek 384 px
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

SHORT = ["Healthy", "BRD", "EUS", "BGD"]   # = SHORT_NAMES di notebook; urutan sama dengan CLASS_NAMES
INFO = {
    "Healthy": ("🟢", "No obvious signs of the three diseases in this photo."),
    "BRD": ("🔴", "Bacterial Red Disease - typically reddish/haemorrhagic spots or patches on the skin and fins."),
    "EUS": ("🟠", "Epizootic Ulcerative Syndrome - typically red spots that progress into open ulcers."),
    "BGD": ("🟣", "Bacterial Gill Disease - affects the gills; look for pale, swollen or damaged gills."),
}

st.set_page_config(page_title="FishDx", page_icon="🐟", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_model(path: str):
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:                       # checkpoint buatan sendiri; fallback ke pickle biasa
        ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["arch"], num_classes=len(ck.get("classes", SHORT)))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


def preprocess(im: Image.Image) -> torch.Tensor:
    """Meniru pipeline evaluasi di FishDx_Experiment.ipynb:
    exif -> RGB -> sisi terpendek maks 384 (LANCZOS) -> squash 256x256 (PIL bilinear)
    -> 224x224 (torch bilinear, antialias) -> normalisasi ImageNet."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    s = SHORT_SIDE / min(w, h)
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    im = im.resize((STORE_SIZE, STORE_SIZE), Image.BILINEAR, reducing_gap=2.0)
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float().div(255).unsqueeze(0)
    x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", antialias=True, align_corners=False)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std


# ---------------------------------------------------------------- UI
st.title("🐟 FishDx")
st.caption("Fish disease screening from a smartphone photo. **Screening aid only - not a diagnosis.** "
           "Trained on carp (Grass Carp, Rohu, Silver Carp) from Bangladesh farms.")

if not CKPT.exists():
    st.error(f"Model file not found: `{CKPT}`")
    st.markdown("Put the exported **`best.pt`** (from `export_best_model()` in the notebook) into the "
                "`model/` folder next to `app.py`, then reload this page.")
    st.stop()

model, ck = load_model(str(CKPT))

with st.sidebar:
    st.header("Settings")
    thresh = st.slider("Low-confidence threshold", 0.30, 0.90, 0.60, 0.05,
                       help="Below this confidence the app asks the user to retake the photo / consult an expert.")
    st.divider()
    st.subheader("Model")
    cfg = ck.get("cfg", {})
    st.write(f"Architecture: `{ck['arch']}`")
    if cfg:
        st.write(f"lr `{cfg.get('lr')}` · batch `{cfg.get('batch_size')}` · "
                 f"{'class-weighted' if cfg.get('class_weighted') else 'plain'} CE")
    st.write(f"File: `{CKPT.name}`")
    st.caption("Tips: one fish per photo, side view, good daylight, fish fills most of the frame, no heavy filters.")

tab_up, tab_cam = st.tabs(["📁 Upload photo", "📷 Take photo"])
with tab_up:
    f_up = st.file_uploader("Upload a photo of the fish", type=["jpg", "jpeg", "png"])
with tab_cam:
    f_cam = st.camera_input("Take a photo")
f = f_up or f_cam

if f is None:
    st.info("Upload or take a photo to get a prediction.")
    st.stop()

im = Image.open(f)
col_img, col_res = st.columns([1, 1])
with col_img:
    st.image(ImageOps.exif_transpose(im), caption="Input photo", use_container_width=True)

with torch.no_grad():
    probs = torch.softmax(model(preprocess(im)), dim=1)[0].tolist()
top = max(range(len(probs)), key=probs.__getitem__)
name = SHORT[top] if top < len(SHORT) else str(top)
icon, desc = INFO.get(name, ("", ""))

with col_res:
    st.subheader(f"{icon} {name}")
    st.metric("Confidence", f"{probs[top]:.0%}")
    st.caption(desc)

if probs[top] < thresh:
    st.warning("Low confidence - the photo may be unclear or outside what the model was trained on. "
               "Retake the photo or consult an aquaculture health expert.")

st.markdown("**Probability per class**")
for i, p in enumerate(probs):
    n = SHORT[i] if i < len(SHORT) else str(i)
    st.progress(min(max(p, 0.0), 1.0), text=f"{INFO.get(n, ('', ''))[0]} {n} - {p:.1%}")

st.info("This is a first-pass screening aid. Confirm any suspected disease with an aquaculture health expert.")
