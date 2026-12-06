import io, json, hashlib
from datetime import datetime
import cv2
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(page_title="KALVETTU | Epigraphy Lab", page_icon="📜", layout="wide")

# Manuscript-inspired visual system
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600;700&family=DM+Sans:wght@400;500;600;700&display=swap');
:root { --ink:#30271f; --muted:#776958; --paper:#f3ead8; --paper2:#e9dcc3; --gold:#a4773f; --line:#cdbb9c; }
.stApp { background: radial-gradient(circle at 15% 0%, #fff9ec 0, #f3ead8 48%, #e8dcc6 100%); color:var(--ink); }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
h1,h2,h3,.serif { font-family:'Cormorant Garamond',serif !important; color:#35271b !important; }
.block-container { padding-top:1.5rem; max-width:1450px; }
[data-testid="stSidebar"] { background:#e8dcc6; border-right:1px solid #cdbb9c; }
[data-testid="stMetric"] { background:#fff9ee; border:1px solid #d8c7a9; padding:14px; border-radius:12px; }
.stButton button, .stDownloadButton button { background:#6f4e2f; color:#fff8e9; border:1px solid #5d4028; border-radius:9px; }
.stButton button:hover, .stDownloadButton button:hover { background:#8a633a; color:white; }
div[data-testid="stFileUploader"] { background:#fff9ee; border:1px dashed #b99b70; padding:12px; border-radius:14px; }
hr { border-color:#cdbb9c; }
.kicker { color:#8b663d; letter-spacing:.18em; font-size:.72rem; font-weight:700; text-transform:uppercase; }
.hero { background:linear-gradient(120deg,#3a2b20,#63482e); color:#f8edda; padding:24px 28px; border-radius:16px; border:1px solid #8d704c; margin-bottom:18px; }
.hero h1 { color:#fff3dc !important; font-size:2.6rem; margin:0; }
.hero p { color:#ead8b9; margin:.25rem 0 0; }
.panel { background:#fff9ee; border:1px solid #d8c7a9; padding:14px 16px; border-radius:13px; }
.smallnote { color:#776958; font-size:.84rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="kicker" style="color:#d9b77e">Digital Epigraphy · Research Workbench</div>
  <h1>KALVETTU <span style="font-size:1.25rem;font-weight:500">/ Binarisation Studio</span></h1>
  <p>Prepare, compare and document image-processing experiments for ancient Tamil inscriptions.</p>
</div>
""", unsafe_allow_html=True)

def pil_to_rgb(pil):
    return np.asarray(pil.convert("RGB"))

def to_gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

def encode_png(arr):
    out = io.BytesIO()
    Image.fromarray(arr).save(out, format="PNG")
    return out.getvalue()

def otsu_threshold(img, invert):
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    t, result = cv2.threshold(img, 0, 255, flag | cv2.THRESH_OTSU)
    return result, float(t)

def threshold_image(img, method, block, c, invert):
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if method == "Otsu":
        return otsu_threshold(img, invert)
    adaptive = cv2.ADAPTIVE_THRESH_MEAN_C if method == "Adaptive Mean" else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    result = cv2.adaptiveThreshold(img, 255, adaptive, flag, block, c)
    return result, None

def process(rgb, cfg):
    gray = to_gray(rgb)
    if cfg["enhancement"] == "Histogram Equalization":
        enhanced = cv2.equalizeHist(gray)
    elif cfg["enhancement"] == "CLAHE":
        enhanced = cv2.createCLAHE(clipLimit=cfg["clip"], tileGridSize=(cfg["tile"], cfg["tile"])).apply(gray)
    else:
        enhanced = gray.copy()

    if cfg["denoise"] == "Gaussian":
        filtered = cv2.GaussianBlur(enhanced, (cfg["kernel"], cfg["kernel"]), 0)
    elif cfg["denoise"] == "Median":
        filtered = cv2.medianBlur(enhanced, cfg["kernel"])
    elif cfg["denoise"] == "Bilateral":
        filtered = cv2.bilateralFilter(enhanced, 9, cfg["bilateral_color"], cfg["bilateral_space"])
    else:
        filtered = enhanced.copy()

    binary, threshold_value = threshold_image(filtered, cfg["method"], cfg["block"], cfg["c"], cfg["invert"])
    if cfg["morphology"] != "None":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg["morph_kernel"], cfg["morph_kernel"]))
        ops = {"Opening": cv2.MORPH_OPEN, "Closing": cv2.MORPH_CLOSE}
        if cfg["morphology"] in ops:
            binary = cv2.morphologyEx(binary, ops[cfg["morphology"]], kernel)
        elif cfg["morphology"] == "Erosion":
            binary = cv2.erode(binary, kernel, iterations=1)
        elif cfg["morphology"] == "Dilation":
            binary = cv2.dilate(binary, kernel, iterations=1)
    return {"gray": gray, "enhanced": enhanced, "filtered": filtered, "binary": binary, "threshold": threshold_value}

with st.sidebar:
    st.markdown("## Experiment controls")
    st.caption("Change one family of settings at a time for interpretable experiments.")
    enhancement = st.selectbox("Contrast enhancement", ["None", "CLAHE", "Histogram Equalization"])
    clip = st.slider("CLAHE clip limit", 1.0, 8.0, 2.0, 0.5)
    tile = st.slider("CLAHE tile grid size", 4, 16, 8)
    st.divider()
    denoise = st.selectbox("Noise reduction", ["None", "Median", "Gaussian", "Bilateral"])
    kernel = st.select_slider("Filter kernel size (odd)", options=[3,5,7,9,11], value=3)
    bilateral_color = st.slider("Bilateral colour sigma", 10, 150, 75, 5)
    bilateral_space = st.slider("Bilateral spatial sigma", 10, 150, 75, 5)
    st.divider()
    method = st.selectbox("Binarisation method", ["Otsu", "Adaptive Gaussian", "Adaptive Mean"])
    block = st.slider("Adaptive neighbourhood (odd)", 3, 101, 31, 2)
    c = st.slider("Adaptive C", -20, 30, 10)
    invert = st.checkbox("Invert foreground/background", False)
    st.divider()
    morphology = st.selectbox("Morphological operation", ["None", "Opening", "Closing", "Erosion", "Dilation"])
    morph_kernel = st.select_slider("Morphology kernel size (odd)", options=[3,5,7,9], value=3)

st.markdown('<div class="kicker">01 / Source material</div>', unsafe_allow_html=True)
uploaded = st.file_uploader("Upload a stone inscription image", type=["png","jpg","jpeg","tif","tiff","bmp"], help="Use a high-quality original where possible. The source file is never overwritten.")
if not uploaded:
    st.markdown("""
    <div class="panel">
    <h3 class="serif">Begin a new experiment</h3>
    <p>Upload a photograph or scan to inspect grayscale conversion, contrast enhancement, denoising and binarisation.</p>
    <p class="smallnote">Recommended: keep the original image unchanged and compare every processed result against it.</p>
    </div>""", unsafe_allow_html=True)
    st.stop()

try:
    pil = Image.open(uploaded)
    rgb = pil_to_rgb(pil)
except Exception as exc:
    st.error(f"Unable to decode this image: {exc}")
    st.stop()

height, width = rgb.shape[:2]
sha = hashlib.sha256(uploaded.getvalue()).hexdigest()
cfg = {"enhancement": enhancement, "clip": clip, "tile": tile, "denoise": denoise, "kernel": kernel,
       "bilateral_color": bilateral_color, "bilateral_space": bilateral_space, "method": method,
       "block": block, "c": c, "invert": invert, "morphology": morphology, "morph_kernel": morph_kernel}
result = process(rgb, cfg)
binary = result["binary"]

m1,m2,m3,m4 = st.columns(4)
m1.metric("Image width", f"{width:,} px")
m2.metric("Image height", f"{height:,} px")
m3.metric("Pixel mode", "RGB")
m4.metric("Foreground ratio", f"{(np.count_nonzero(binary == 0 if not invert else binary == 255)/binary.size)*100:.1f}%")

st.markdown('<div class="kicker">02 / Processing result</div>', unsafe_allow_html=True)
view = st.radio("Preview layout", ["Original vs processed", "Processing stages"], horizontal=True)
if view == "Original vs processed":
    a,b = st.columns(2)
    with a:
        st.markdown("**Original inscription**")
        st.image(rgb, use_container_width=True)
    with b:
        st.markdown(f"**{method} output**")
        st.image(binary, clamp=True, use_container_width=True)
else:
    cols = st.columns(4)
    stages = [("Grayscale", result["gray"]), ("Enhanced", result["enhanced"]), ("Denoised", result["filtered"]), ("Binary", binary)]
    for col,(label,img) in zip(cols, stages):
        with col:
            st.markdown(f"**{label}**")
            st.image(img, clamp=True, use_container_width=True)

st.markdown('<div class="kicker">03 / Method comparison</div>', unsafe_allow_html=True)
with st.expander("Compare Otsu, Adaptive Mean and Adaptive Gaussian on the same preprocessed image", expanded=True):
    compare = st.checkbox("Run three-method comparison", value=False)
    if compare:
        c1,c2,c3 = st.columns(3)
        for col, meth in zip([c1,c2,c3], ["Otsu","Adaptive Mean","Adaptive Gaussian"]):
            arr, tv = threshold_image(result["filtered"], meth, block, c, invert)
            with col:
                st.markdown(f"**{meth}**")
                st.image(arr, clamp=True, use_container_width=True)
                st.caption(f"Threshold: {tv:.1f}" if tv is not None else f"Block {block} · C {c}")

st.markdown('<div class="kicker">04 / Experiment record</div>', unsafe_allow_html=True)
threshold_label = f"Global Otsu threshold = {result['threshold']:.2f}" if result["threshold"] is not None else f"{method}: block={block}, C={c}"
st.markdown(f'<div class="panel"><b>{threshold_label}</b><br><span class="smallnote">OpenCV {cv2.__version__} · SHA-256 {sha[:20]}…</span></div>', unsafe_allow_html=True)

settings = {
    "project": "KALVETTU",
    "application": "Binarisation Studio",
    "version": "2.0.0",
    "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    "input_filename": uploaded.name,
    "input_sha256": sha,
    "dimensions": {"width": int(width), "height": int(height)},
    "opencv_version": cv2.__version__,
    "settings": cfg,
    "threshold_value": result["threshold"],
    "notes": "Visual preprocessing experiment only; no OCR accuracy claim is implied."
}
stem = uploaded.name.rsplit(".",1)[0]
d1,d2 = st.columns(2)
d1.download_button("Download processed PNG", encode_png(binary), f"{stem}_kalvettu_binary.png", "image/png", use_container_width=True)
d2.download_button("Download experiment JSON", json.dumps(settings, indent=2), f"{stem}_kalvettu_experiment.json", "application/json", use_container_width=True)

st.markdown("---")
st.markdown('<p class="smallnote">KALVETTU Research Workbench · Preserve source images · Validate stroke preservation before using outputs for model training.</p>', unsafe_allow_html=True)
