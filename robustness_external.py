"""Robustness check on an EXTERNAL image set (e.g. Kaggle "Freshwater Fish Disease Aquaculture in South Asia").

Sub-folder names are used as the SOURCE label. Folders whose name contains
  "healthy" -> Healthy,  "red" -> BRD (bacterial red disease),  "gill" -> BGD (bacterial gill disease)
are compared with the model's prediction ("agreement with the source label").
All other folders (Aeromoniasis, Saprolegniasis, parasitic, viral ...) have NO equivalent class in our
4-class model, so only the behaviour (predicted class, confidence, low-confidence warning) is reported.
Change the mapping with e.g.   --map "red=BRD" --map "gill=BGD" --map "healthy=Healthy"

IMPORTANT: source labels come from the dataset uploader, not from an expert we verified, so report
"agreement with the source label", never "accuracy". --train-dir additionally checks for (near-)duplicate
images between the external set and our training data (exact copies and re-saved/resized copies).

Outputs (in --out, default robustness_external/): predictions.csv, summary.md (paste into the report),
overview.png.   Preprocessing is identical to app.py / the evaluation pipeline of the notebook.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from fishdx_streamlit.model import build_model

# ============================== PATHS ==============================
DATASET_DIR = r"fishdx/data/Freshwater_Fish_Disease_Aquaculture_in_south_asia"
CKPT_PATH = r"fishdx_streamlit/model/best.pt"                                                      
TRAIN_DIR = r"fishdx/data/raw"                  
OUT_DIR = r"robustness_external"

HERE = Path(__file__).resolve().parent


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else (HERE / p)

CLASSES = ["Healthy", "BRD", "EUS", "BGD"]
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMG_SIZE, STORE_SIZE, SHORT_SIDE = 224, 256, 384
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEFAULT_MAP = {"healthy": "Healthy", "red": "BRD", "gill": "BGD"}


def preprocess(im):
    """Same as app.py: exif -> RGB -> short side <=384 (LANCZOS) -> squash 256x256 -> 224x224 (antialias) -> ImageNet norm."""
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    s = SHORT_SIDE / min(w, h)
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    im = im.resize((STORE_SIZE, STORE_SIZE), Image.BILINEAR, reducing_gap=2.0)
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float().div(255).unsqueeze(0)
    x = F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", antialias=True, align_corners=False)
    return (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def map_folder(name, mapping):
    low = name.lower()
    for key, cls in mapping.items():
        if key in low:
            return cls
    return None


GENERIC = {"images", "image", "img", "imgs", "train", "test", "val", "valid", "validation", "data", "dataset"}


def class_folder(p, root):
    """Name of the deepest folder between root and the file that is not a generic split/container name."""
    for part in reversed(p.relative_to(root).parts[:-1]):
        if part.lower() not in GENERIC:
            return part
    return p.parent.name


def dhash(path):
    try:
        im = Image.open(path); im.draft("L", (64, 64))
        a = np.asarray(ImageOps.exif_transpose(im).convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
        bits = (a[:, 1:] > a[:, :-1]).flatten()
        return int("".join("1" if b else "0" for b in bits), 2)
    except Exception:
        return None


def overlap_check(ext_files, train_dir):
    tr = sorted(p for p in Path(train_dir).rglob("*") if p.suffix.lower() in EXT)
    if not tr:
        return None
    print(f"overlap check: hashing {len(ext_files)} external and {len(tr)} training images ...")
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
    tr_md5 = {md5(p) for p in tr}
    exact = [p for p in ext_files if md5(p) in tr_md5]
    th = np.array([h for h in (dhash(p) for p in tr) if h is not None], dtype=np.uint64)
    near = []
    for p in ext_files:
        h = dhash(p)
        if h is None:
            continue
        x = np.bitwise_xor(th, np.uint64(h))
        d = np.array([bin(int(v)).count("1") for v in x]) if len(x) < 5000 else np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
        if d.min() <= 4:
            near.append(p)
    return {"n_train": len(tr), "exact": len(exact), "near": len(near), "near_files": [str(p) for p in near[:20]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default=DATASET_DIR)
    ap.add_argument("--ckpt", default=CKPT_PATH)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--threshold", type=float, default=0.60, help="low-confidence threshold (same default as the app)")
    ap.add_argument("--map", action="append", default=[], help='folder keyword=Class, e.g. "red=BRD"; repeat; replaces the default map')
    ap.add_argument("--train-dir", default=TRAIN_DIR, help="folder with our training images, for the duplicate check")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    mapping = dict(kv.split("=", 1) for kv in a.map) if a.map else DEFAULT_MAP
    bad = [v for v in mapping.values() if v not in CLASSES]
    if bad:
        raise SystemExit(f"Unknown class in --map: {bad}; use one of {CLASSES}")

    root = resolve(a.dataset)
    if not root.is_dir():
        raise SystemExit(f"Dataset folder not found: {root}\nEdit DATASET_DIR at the top of this file (the unzipped Kaggle folder).")
    a.ckpt = str(resolve(a.ckpt))
    if not Path(a.ckpt).is_file():
        raise SystemExit(f"Checkpoint not found: {a.ckpt}\nCopy best.pt to fishdx_streamlit/model/best.pt or edit CKPT_PATH at the top of this file.")
    a.out = str(resolve(a.out))
    a.train_dir = str(resolve(a.train_dir)) if a.train_dir else None
    if a.train_dir and not Path(a.train_dir).is_dir():
        print(f"(duplicate check skipped: TRAIN_DIR not found: {a.train_dir})"); a.train_dir = None
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXT)
    if not files:
        raise SystemExit(f"No images found under {root}")
    folders = sorted({class_folder(p, root) for p in files})
    print("\nFolder -> expected class (None = no equivalent class in our model):")
    for f in folders:
        print(f"  {f:<55} -> {map_folder(f, mapping)}   ({sum(class_folder(p, root) == f for p in files)} images)")
    print("If a mapping is wrong, use --map (see --help). Running the model ...\n")

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = build_model(ck["arch"], num_classes=len(ck.get("classes", CLASSES)))
    m.load_state_dict(ck["state_dict"]); m.to(a.device).eval()

    rows, skipped, batch, meta = [], 0, [], []

    def flush():
        if not batch:
            return
        with torch.no_grad():
            pr = torch.softmax(m(torch.cat(batch).to(a.device)), 1).cpu().numpy()
        for (p, src), q in zip(meta, pr):
            top = int(q.argmax())
            rows.append({"file": str(p.relative_to(root)), "source_folder": src, "expected": map_folder(src, mapping) or "",
                         "pred": CLASSES[top], "confidence": round(float(q[top]), 4),
                         "low_conf": int(q[top] < a.threshold), **{f"p_{c}": round(float(v), 4) for c, v in zip(CLASSES, q)}})
        batch.clear(); meta.clear()

    for p in files:
        try:
            batch.append(preprocess(Image.open(p))); meta.append((p, class_folder(p, root)))
        except Exception as e:
            skipped += 1; print(f"  skipped {p.name}: {e}")
        if len(batch) == a.batch:
            flush()
    flush()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    by = defaultdict(list)
    for r in rows:
        by[r["source_folder"]].append(r)
    L = [f"# External robustness check\n",
         f"- Model: `{a.ckpt}` ({ck['arch']}); images evaluated: {len(rows)} (skipped unreadable: {skipped}); low-confidence threshold: {a.threshold:.2f}",
         "- Source labels are the uploader's, not verified by an expert: values are **agreement with the source label**, not accuracy.\n"]

    L += ["## A. Folders with an equivalent class in our model", "",
          "| Source folder | Expected | n | Agreement (95% CI) | Mean conf. | Low-conf. % | Agreement if conf. >= thr. (coverage) |", "|---|---|---|---|---|---|---|"]
    conf_mat = {}
    for f in folders:
        exp = map_folder(f, mapping)
        if not exp:
            continue
        v = by[f]; n = len(v); k = sum(r["pred"] == exp for r in v); lo, hi = wilson(k, n)
        hc = [r for r in v if not r["low_conf"]]; kh = sum(r["pred"] == exp for r in hc)
        L.append(f"| {f} | {exp} | {n} | {k / n:.2f} ({lo:.2f}–{hi:.2f}) | {np.mean([r['confidence'] for r in v]):.2f} | "
                 f"{100 * np.mean([r['low_conf'] for r in v]):.0f}% | {kh / len(hc):.2f} ({100 * len(hc) / n:.0f}%) |" if hc else
                 f"| {f} | {exp} | {n} | {k / n:.2f} ({lo:.2f}–{hi:.2f}) | {np.mean([r['confidence'] for r in v]):.2f} | 100% | – |")
        conf_mat[f] = Counter(r["pred"] for r in v)
    L += ["", "Predicted class per folder (counts):", "", "| Source folder | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    for f, c in conf_mat.items():
        L.append(f"| {f} | " + " | ".join(str(c.get(k, 0)) for k in CLASSES) + " |")
    agree = [r for r in rows if r["expected"] and r["pred"] == r["expected"]]
    dis = [r for r in rows if r["expected"] and r["pred"] != r["expected"]]
    if agree and dis:
        L += ["", f"Mean confidence when the prediction agrees with the source label: {np.mean([r['confidence'] for r in agree]):.2f}; "
                  f"when it disagrees: {np.mean([r['confidence'] for r in dis]):.2f} "
                  f"(low-confidence warning fires on {100 * np.mean([r['low_conf'] for r in dis]):.0f}% of the disagreements)."]

    L += ["", "## B. Folders WITHOUT an equivalent class (behaviour only)", "",
          "| Source folder | n | Predicted class distribution | Mean conf. | Low-conf. % |", "|---|---|---|---|---|"]
    for f in folders:
        if map_folder(f, mapping):
            continue
        v = by[f]; c = Counter(r["pred"] for r in v)
        L.append(f"| {f} | {len(v)} | " + ", ".join(f"{k} {100 * c.get(k, 0) / len(v):.0f}%" for k in CLASSES) +
                 f" | {np.mean([r['confidence'] for r in v]):.2f} | {100 * np.mean([r['low_conf'] for r in v]):.0f}% |")

    if a.train_dir:
        ov = overlap_check(files, a.train_dir)
        if ov:
            L += ["", "## C. Overlap with our training data", "",
                  f"Compared with {ov['n_train']} training images: exact copies {ov['exact']}, near-duplicates incl. exact copies (dHash distance <= 4) {ov['near']}. "
                  + ("Remove these from the external set (or state it) before claiming independence." if ov["exact"] or ov["near"] else "No overlap found, so the set can be called external with respect to the files.")]
            if ov["near_files"]:
                L += ["", "Examples: " + ", ".join(f"`{x}`" for x in ov["near_files"][:10])]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 0.55 * len(folders) + 2.2), gridspec_kw={"width_ratios": [1.1, 1]})
    M = np.array([[sum(r["pred"] == c for r in by[f]) / len(by[f]) for c in CLASSES] for f in folders])
    ax[0].imshow(M, vmin=0, vmax=1, cmap="Blues")
    for i, f in enumerate(folders):
        for j in range(4):
            ax[0].text(j, i, f"{M[i, j] * 100:.0f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > .55 else "black")
    ax[0].set_xticks(range(4), CLASSES); ax[0].set_yticks(range(len(folders)), [f"{f[:34]} ({map_folder(f, mapping) or '–'})" for f in folders], fontsize=7)
    ax[0].set_title("Predicted class per source folder (% of images)\n(expected class in brackets)", fontsize=9)
    data = [[r["confidence"] for r in by[f]] for f in folders]
    try:
        ax[1].boxplot(data, orientation="horizontal")
    except TypeError:                                   # older matplotlib
        ax[1].boxplot(data, vert=False)
    ax[1].set_yticks([])
    ax[1].axvline(a.threshold, color="#e76f51", ls="--", lw=1); ax[1].set_xlim(0.2, 1.02); ax[1].invert_yaxis()
    ax[1].set_xlabel("confidence (dashed = low-confidence threshold)"); ax[1].set_title("Confidence per source folder", fontsize=9)
    ax[1].spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(out / "overview.png", dpi=200); plt.close()
    print("\n".join(L)); print(f"\nSaved to {out}/ (predictions.csv, summary.md, overview.png)")


if __name__ == "__main__":
    main()
