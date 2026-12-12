"""FishDx - Streamlit demo: foto ikan -> prediksi Healthy / BRD / EUS / BGD."""
import io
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
    "Healthy": ("🟢", "No obvious signs of the three diseases in this photo. This does not rule out disease."),
    "BRD": ("🔴", "Bacterial Red Disease - typically reddish/haemorrhagic spots or patches on the skin and fins."),
    "EUS": ("🟠", "Epizootic Ulcerative Syndrome - typically red spots that progress into open ulcers."),
    "BGD": ("🟣", "Bacterial Gill Disease - affects the gills; look for pale, swollen or damaged gills."),
}

st.set_page_config(page_title="FishDx", page_icon="🐟", layout="wide")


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


# ---------------------------------------------------------------- UI assets
from urllib.parse import quote

COLORS = {"Healthy": "#22c55e", "BRD": "#ef4444", "EUS": "#f59e0b", "BGD": "#a855f7"}


def _data_uri(svg: str) -> str:
    return "data:image/svg+xml;utf8," + quote(svg)


_WAVE_TOP = _data_uri(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 800 400' preserveAspectRatio='none'>"
    "<path d='M800 0V330C700 360 640 250 540 220C430 190 380 120 300 60C260 30 240 10 220 0Z' "
    "fill='rgba(40,80,165,0.22)'/>"
    "<path d='M800 0V190C730 210 680 140 600 110C540 85 500 40 470 0Z' fill='rgba(60,110,200,0.16)'/></svg>")
_WAVE_BOTTOM = _data_uri(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 600 300' preserveAspectRatio='none'>"
    "<path d='M0 300V120C80 60 170 70 260 130C340 185 430 215 600 300Z' fill='rgba(40,80,165,0.24)'/>"
    "<path d='M0 300V200C90 160 170 170 250 220C310 255 380 280 440 300Z' fill='rgba(60,110,200,0.16)'/></svg>")
_CLOUD = _data_uri(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='#3b8cff' "
    "stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M7 18.5a4.5 4.5 0 0 1-.7-8.95A6 6 0 0 1 17.6 8.9 4.8 4.8 0 0 1 17.5 18.5'/>"
    "<path d='M12 20V11.5M8.8 14.5 12 11.3l3.2 3.2'/></svg>")


def load_css() -> None:
    css = (APP_DIR / "style.css").read_text(encoding="utf-8")
    css = (css.replace("__WAVE_TOP__", _WAVE_TOP).replace("__WAVE_BOTTOM__", _WAVE_BOTTOM)
              .replace("__CLOUD__", _CLOUD))
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


LOGO = """<svg viewBox="0 0 120 90" xmlns="http://www.w3.org/2000/svg">
<defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#6cb6ff"/><stop offset="1" stop-color="#2563eb"/></linearGradient></defs>
<path d="M92 45 L116 22 Q112 45 116 68Z" fill="url(#lg)"/>
<path d="M18 46 C22 22 54 10 82 30 C92 38 92 52 82 60 C54 80 20 72 18 46Z" fill="url(#lg)"/>
<path d="M42 18 L56 4 L70 22Z" fill="#3b82f6"/><path d="M52 66 L62 80 L74 64Z" fill="#3b82f6"/>
<path d="M40 30 C34 40 34 52 42 62" fill="none" stroke="#bfdcff" stroke-width="3" stroke-linecap="round" opacity=".7"/>
<circle cx="30" cy="42" r="5.5" fill="#fff"/><circle cx="29" cy="42" r="2.6" fill="#0b1b3a"/></svg>"""


def fish_svg(uid: str, top: str, bottom: str, fin: str) -> str:
    return f"""<svg viewBox="0 0 170 70" xmlns="http://www.w3.org/2000/svg">
<defs><linearGradient id="g{uid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{top}"/><stop offset="1" stop-color="{bottom}"/></linearGradient></defs>
<path d="M136 34 L166 12 Q158 34 166 56Z" fill="{fin}"/>
<path d="M58 18 L74 3 L98 19Z" fill="{fin}"/><path d="M84 52 L96 64 L108 50Z" fill="{fin}" opacity=".85"/>
<path d="M10 36 C26 14 96 8 138 33 C100 58 30 60 10 36Z" fill="url(#g{uid})"/>
<path d="M44 20 C56 34 56 44 46 54" fill="none" stroke="rgba(0,0,0,.18)" stroke-width="2.5"/>
<circle cx="26" cy="33" r="3.6" fill="#fff"/><circle cx="25.4" cy="33" r="1.8" fill="#111"/></svg>"""


SAMPLES = [("Grass Carp", "#b7ad78", "#7d7447", "#8b7f4e"),
           ("Rohu", "#a9a79c", "#6b6558", "#7d6a55"),
           ("Silver Carp", "#e3e8ee", "#a9b4c2", "#b8c2cf")]

SPARK = ('<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="M12 2l2.3 7.2L21.5 12l-7.2 2.8L12 22l-2.3-7.2L2.5 12l7.2-2.8z" fill="#6cb6ff"/></svg>')
CHECK = ('<svg viewBox="0 0 24 24" fill="none" stroke="#3b8cff" stroke-width="2.8" stroke-linecap="round" '
         'stroke-linejoin="round" xmlns="http://www.w3.org/2000/svg"><path d="M4 12.5l5 5L20 6.5"/></svg>')
TIPS_ART = """<svg viewBox="0 0 220 150" xmlns="http://www.w3.org/2000/svg">
<g transform="rotate(-8 70 80)"><rect x="12" y="38" width="92" height="76" rx="9" fill="#d8e8fb"/>
<rect x="18" y="44" width="80" height="64" rx="6" fill="#6ea8ee"/><circle cx="40" cy="62" r="8" fill="#f6c453"/>
<path d="M18 108 L52 74 L72 94 L84 82 L98 96 V108Z" fill="#3f9b8a"/></g>
<g transform="rotate(4 140 85)"><rect x="82" y="50" width="110" height="82" rx="9" fill="#e8f1fd"/>
<rect x="88" y="56" width="98" height="70" rx="6" fill="#2f6fd6"/>
<path d="M104 92 C114 76 152 74 168 90 C152 106 114 108 104 92Z" fill="#d7dde6"/>
<path d="M168 90 L180 80 L178 92 L180 102Z" fill="#b8c2cf"/><circle cx="115" cy="88" r="2.6" fill="#222"/></g>
<path d="M170 20 l4 -10 M182 26 l9 -6 M190 40 l11 -1" stroke="#3b8cff" stroke-width="3" stroke-linecap="round"/></svg>"""

# ---------------------------------------------------------------- UI
st.session_state.setdefault("reset_n", 0)
load_css()

model_ok = CKPT.exists()
if model_ok:
    model, ck = load_model(str(CKPT))

with st.sidebar:
    with st.container(key="settings_card"):
        st.subheader(":material/settings: Settings")
        thresh = st.slider("Low confidence threshold", 0.30, 0.90, 0.80, 0.05,
                           help="Below this confidence the app asks the user to retake the photo / consult an expert.")
    st.divider()
    st.subheader(":material/lightbulb: Tips")
    st.markdown(f'<div class="tips-art">{TIPS_ART}</div>'
                '<ul class="tips">' + "".join(f"<li>{CHECK}<span>{t}</span></li>" for t in
                ["One fish per photo", "Side view", "Good lighting", "No heavy filters"]) + "</ul>",
                unsafe_allow_html=True)
    if model_ok:
        with st.expander("Model info"):
            cfg = ck.get("cfg", {})
            st.write(f"Architecture: `{ck['arch']}`")
            if cfg:
                st.write(f"lr `{cfg.get('lr')}` · batch `{cfg.get('batch_size')}` · "
                         f"{'class-weighted' if cfg.get('class_weighted') else 'plain'} CE")
            st.write(f"File: `{CKPT.name}`")

st.markdown(f'<div class="hero">{LOGO}<h1>Fish<span class="dx">Dx</span></h1></div>'
            '<p class="hero-sub">Fast &amp; simple AI fish recognition. Upload a photo, and get a prediction — '
            'powered by modern deep learning.</p>', unsafe_allow_html=True)

if not model_ok:
    st.error(f"Model file not found: `{CKPT}`")
    st.markdown("Put the exported **`best.pt`** (from `export_best_model()` in the notebook) into the "
                "`model/` folder next to `app.py`, then reload this page.")
    st.stop()

MODES = [":material/image: Upload photo", ":material/photo_camera: Take photo"]
MODE_CAM = MODES[1]


def clear_photo() -> None:
    st.session_state["photo"] = None
    st.session_state["reset_n"] += 1       # key baru -> uploader & kamera ter-reset


st.session_state.setdefault("photo", None)   # bytes foto yang sudah di-upload / diambil
n = st.session_state["reset_n"]

# ---------------------------------------------------------------- INPUT VIEW (belum ada foto)
if st.session_state["photo"] is None:
    # Bukan st.tabs: st.tabs merender semua tab sekaligus sehingga kamera selalu menyala.
    # Dengan selector ini widget kamera baru dibuat (dan kamera baru aktif) saat "Take photo" dipilih.
    mode = st.segmented_control("Input mode", MODES, default=MODES[0], key="input_mode",
                                label_visibility="collapsed") or MODES[0]
    f = None
    if mode == MODE_CAM:
        f = st.camera_input("Take photo", label_visibility="collapsed", key=f"cam_{n}")
    else:
        f = st.file_uploader("Upload a photo of the fish", type=["jpg", "jpeg", "png"],
                             label_visibility="collapsed", key=f"up_{n}")
    if f is not None:
        st.session_state["photo"] = f.getvalue()
        st.rerun()                           # langsung pindah ke tampilan result

    st.markdown('<div class="samples">' + "".join(
        f'<div class="sample">{fish_svg(str(i), top, bottom, fin)}<div>{label}</div></div>'
        for i, (label, top, bottom, fin) in enumerate(SAMPLES)) + "</div>", unsafe_allow_html=True)
    with st.container(key="statusbar"):
        st.markdown(f'<div class="status"><span class="spark">{SPARK}</span>'
                    '<span>Upload or take a photo to get a prediction.</span></div>', unsafe_allow_html=True)
    st.stop()

# ---------------------------------------------------------------- RESULT VIEW
st.button("Clear photo", icon=":material/delete:", key="clear_btn", on_click=clear_photo)

im = Image.open(io.BytesIO(st.session_state["photo"]))
st.write("")
col_img, col_res = st.columns(2)
with col_img:
    _img = ImageOps.exif_transpose(im)
    try:
        st.image(_img, caption="Input photo", width="stretch")
    except TypeError:                      # Streamlit lama (< 1.50)
        st.image(_img, caption="Input photo", use_container_width=True)

with torch.no_grad():
    probs = torch.softmax(model(preprocess(im)), dim=1)[0].tolist()
top = max(range(len(probs)), key=probs.__getitem__)
name = SHORT[top] if top < len(SHORT) else str(top)
icon, desc = INFO.get(name, ("", ""))

with col_res:
    st.markdown(f'<div class="res-card"><div class="lbl">Prediction</div>'
                f'<div class="name"><span class="dot" style="background:{COLORS.get(name, "#3b82f6")}"></span>{name}</div>'
                f'<div class="lbl" style="margin-top:.8rem">Confidence</div>'
                f'<div class="conf">{probs[top]:.0%}</div><div class="desc">{desc}</div></div>',
                unsafe_allow_html=True)

if probs[top] < thresh:
    st.warning("Low confidence - the photo may be unclear or outside what the model was trained on. "
               "Retake the photo or consult an aquaculture health expert.")

rows = "".join(
    f'<div class="bar-row"><span class="n">{SHORT[i] if i < len(SHORT) else i}</span>'
    f'<span class="t"><span class="f" style="display:block;width:{min(max(p, 0), 1) * 100:.1f}%;'
    f'background:{COLORS.get(SHORT[i] if i < len(SHORT) else "", "#3b82f6")}"></span></span>'
    f'<span class="p">{p:.1%}</span></div>' for i, p in enumerate(probs))
st.markdown(f'<div class="bars"><div class="bars-title">Probability per class</div>{rows}</div>', unsafe_allow_html=True)

st.info("This is a first-pass screening aid, not a diagnosis. Confirm any suspected disease with an aquaculture "
        "health expert. Trained mainly on carp (Grass Carp, Rohu, Silver Carp) from Bangladesh farms, plus "
        "mixed-source images from India and the web; it can be wrong with high confidence on photos from other "
        "cameras, farms or species.")