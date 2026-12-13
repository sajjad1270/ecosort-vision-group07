"""EcoSort Vision | CSE437, Group 07 | Streamlit deployment."""
import io
import base64
import inspect
from html import escape
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import streamlit as st

from model_utils import EXPECTED_CLASSES, REVIEW_THRESHOLD, load_model, predict

st.set_page_config(
    page_title="EcoSort Vision | Waste Classifier", page_icon="♻️", layout="wide",
    initial_sidebar_state="auto",
)

st.markdown("""
<style>
.block-container {max-width: 1150px; padding-top: 3.9rem; padding-bottom: 2rem;}
.eco-hero {background:linear-gradient(115deg,#123b32,#164f45);padding:18px 25px;border-radius:16px;color:#ffffff;margin-bottom:0;}
.eco-hero h1 {color:#ffffff;margin:0 0 5px 0;padding:0;font-size:2rem;}
.eco-hero p {color:#d8f5e8;margin:0;}
.meta {font-size:0.9rem;opacity:0.88}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="eco-hero">
  <h1>♻️ EcoSort Vision</h1>
  <p>AI-Based Waste Material Classification for Smart Recycling</p>
  <p class="meta" style="margin-top:3px">Group 07 · CSE437 Computer Vision · Energy &amp; Environment</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading Group 07's trained MobileNetV2 model...")
def get_model():
    return load_model()

try:
    model, preprocess, classes = get_model()
except Exception as exc:
    st.error("The model could not be loaded. Please check that mobilenet_v2_best.pth is in the GitHub repository next to app.py.")
    with st.expander("Technical details"):
        st.exception(exc)
    st.stop()

with st.sidebar:
    st.header("About this project")
    st.write("**Model:** MobileNetV2 (trained by Group 07)")
    st.write("**Dataset:** RealWaste — 4,752 images, 9 material classes")
    st.write("**Published Milestone 4 test accuracy:** 84.99% on the held-out RealWaste test split")
    st.caption("Test accuracy is a dataset-level measurement and does not guarantee any single prediction.")
    st.link_button("View source dataset", "https://archive.ics.uci.edu/dataset/908/realwaste")
    with st.expander("Supported waste classes"):
        for name in EXPECTED_CLASSES:
            st.write("• " + name)
    st.divider()
    st.caption("Educational demonstration only. Not a physical sorting robot or hazardous-waste guidance.")

# This directory contains nine unmodified JPEGs and a source manifest.
# The sample name is a reference label. Only pixels go through predict().
SAMPLES = Path(__file__).resolve().parent / "demo_images"
FILES = [SAMPLES / (label.lower().replace(" ", "_") + ".jpg") for label in EXPECTED_CLASSES]
BAD_IMAGE = (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError)


def read_photo(data):
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        return im.copy()


@st.cache_data(show_spinner=False, max_entries=18)
def thumbnail(data):
    """Only bundled public examples are passed to this cache."""
    im = read_photo(data).convert("RGB")
    im.thumbnail((360, 360), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def choose(index):
    st.session_state.eco_selected = index


def demo_gallery():
    thumbs, photos = {}, {}
    for i, path in enumerate(FILES):
        try:
            data = path.read_bytes()
            thumbs[i] = thumbnail(data)
            photos[i] = data
        except BAD_IMAGE:
            continue
    if not photos:
        st.warning("Sample photos are missing. Add the demo_images folder next to app.py. You can still upload a photo.")
        return None, None, None
    if st.session_state.get("eco_selected") not in photos:
        choose(next(iter(photos)))
    active = st.session_state.eco_selected
    # The whole native button, including its thumbnail, can be clicked or focused.
    style = """
    .st-key-eco_grid [class*="st-key-ecopic_"],
    .st-key-eco_grid [data-testid="stButton"] {width:100%!important;min-width:0;}
    .st-key-eco_grid [class*="st-key-ecopic_"] button {
      width:100%; display:flex; flex-direction:column; padding:4px 4px 0;
      gap:0; border:1px solid rgba(125,148,142,.43); border-radius:13px;
      background:transparent; overflow:hidden; transition:border-color .15s, box-shadow .15s;
    }
    .st-key-eco_grid [class*="st-key-ecopic_"] button:hover {
      color:inherit; border-color:#22866b; box-shadow:0 2px 9px #16594522;
    }
    .st-key-eco_grid [class*="st-key-ecopic_"] button:focus-visible {
      outline:3px solid #38ad8b; outline-offset:2px;
    }
    .st-key-eco_grid [class*="st-key-ecopic_"] button::before {
      content:""; width:100%; height:clamp(92px,8vw,120px); border-radius:9px;
      background-position:center; background-repeat:no-repeat; background-size:cover;
      background-color:#84989126; display:block; flex:none;
    }
    .st-key-eco_grid [class*="st-key-ecopic_"] button p {
      white-space:normal; overflow-wrap:normal; font-size:0.86rem; line-height:1.12;
      min-height:38px; font-weight:600; display:flex; align-items:center; justify-content:center;
    }
    .st-key-eco_grid [data-testid="stHorizontalBlock"] {flex-wrap:nowrap;gap:0.6rem;}
    .st-key-eco_grid [data-testid="stColumn"] {min-width:0!important;flex:1 1 0!important;}
    @media (max-width:740px) {
      .st-key-eco_grid [data-testid="stHorizontalBlock"] {gap:0.32rem;}
      .st-key-eco_grid [class*="st-key-ecopic_"] button::before {height:21vw;}
      .st-key-eco_grid [class*="st-key-ecopic_"] button p {font-size:clamp(10px,2.7vw,13px);overflow-wrap:anywhere;}
      .eco-hero {padding:15px;}
      .eco-hero h1 {font-size:1.55rem;}
    }
    """
    for i, src in thumbs.items():
        style += f'.st-key-eco_grid .st-key-ecopic_{i} button::before {{background-image:url("{src}");}}'
    style += f""".st-key-eco_grid .st-key-ecopic_{active} button {{
         border-color:#10805f; box-shadow:inset 0 0 0 2px #10805f; background:#1ca57615; color:inherit;
    }}"""
    st.html("<style>" + style + "</style>")
    # Support the old and new Streamlit button width APIs.
    full_width = ({"width": "stretch"} if "width" in inspect.signature(st.button).parameters
                  else {"use_container_width": True})
    with st.container(key="eco_grid"):
        for row in range(3):
            columns = st.columns(3, gap="small")
            for col, cell in enumerate(columns):
                i = row * 3 + col
                with cell:
                    st.button(EXPECTED_CLASSES[i], key=f"ecopic_{i}", disabled=i not in photos,
                              on_click=choose, args=(i,), **full_width)
    if len(photos) != len(FILES):
        st.warning("Missing or unreadable sample files: " + ", ".join(
            f.name for j, f in enumerate(FILES) if j not in photos))
    return read_photo(photos[active]), EXPECTED_CLASSES[active], thumbs[active]


def upload_photo():
    file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"],
                            accept_multiple_files=False)
    picture = None
    if file is not None:
        if file.size > 15 * 1024 * 1024:
            st.error("Choose a file no larger than 15 MB.")
        else:
            try:
                picture = read_photo(file.getvalue())
            except BAD_IMAGE:
                st.error("This file is not a readable image. Try another JPG or PNG.")
    if picture is not None:
        st.image(picture, caption="Your uploaded waste photo", width=320)
    pressed = st.button("🔍 Classify Image", type="primary", disabled=picture is None)
    return picture if pressed else None


def show_result(picture, reference=None, preview=None):
    st.markdown("#### Prediction results")
    if picture is None:
        st.caption("Choose a sample or upload a photo and click Classify Image.")
        return
    with st.spinner("Classifying this image..."):
        ranked = predict(picture, model, preprocess, classes)
    best, confidence = ranked[0]
    # Keep the class printed on the card separate from the model output.
    if reference is not None:
        ok = best == reference
        status = "Matches label" if ok else "Different prediction"
        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:16px;margin:4px 0">
          <img src="{preview}" alt="Selected {escape(reference)} sample"
               style="width:100px;height:100px;border-radius:12px;object-fit:contain">
          <div><div style="opacity:.75;font-size:.86rem">Dataset label</div>
            <div style="font-weight:650;font-size:1.1rem">{escape(reference)}</div>
            <span style="display:inline-block;border-radius:6px;padding:3px 9px;margin-top:5px;
                color:{'#12563e' if ok else '#843c0d'};background:{'#dff5e8' if ok else '#ffebcd'};
                font-size:.85rem;font-weight:600">{status}</span></div>
        </div>""", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="display:flex;justify-content:space-between;gap:14px;flex-wrap:wrap;
                background:#20846310;border-radius:12px;padding:14px 16px">
      <div><div style="opacity:.78;font-size:.85rem">Predicted material</div>
        <strong style="font-size:1.25rem">{escape(best)}</strong></div>
      <div><div style="opacity:.78;font-size:.85rem">Model confidence</div>
        <strong style="font-size:1.25rem">{confidence:.2%}</strong></div>
    </div>""", unsafe_allow_html=True)
    if confidence < REVIEW_THRESHOLD:
        st.warning("Low-confidence result — please review the image manually.")
    elif reference is None:
        st.info("Check the result manually if the image contains mixed materials.")
    bars = []
    for idx, (label, score) in enumerate(ranked[:3]):
        pct = min(100.0, max(0.0, 100 * score))
        bars.append(f"""
        <div style="margin-top:12px"><div style="display:flex;justify-content:space-between;
             gap:8px;font-size:.93rem"><span>{escape(label)}</span><b>{pct:.2f}%</b></div>
        <div style="background:#9ea9a830;height:7px;border-radius:5px;margin-top:5px">
        <div style="width:{pct:.4f}%;height:100%;border-radius:5px;
             background:{'#168568' if idx == 0 else '#81ad9f'}"></div></div></div>""")
    st.markdown("<div><strong>Top 3 predictions</strong>" + "".join(bars) + "</div>", unsafe_allow_html=True)
    with st.expander("Show all nine model scores"):
        for label, probability in ranked:
            st.write(f"{label}: {probability:.2%}")


mode = st.radio("Choose an image source", ("Try a sample", "Upload a photo"),
                horizontal=True, label_visibility="collapsed", key="eco_mode")
sample_mode = mode == "Try a sample"
if sample_mode:
    st.caption("Click any photo to classify it. The first example runs automatically.")
else:
    st.caption("Choose a JPG, JPEG or PNG of one main material. Maximum size 15 MB.")

left, right = st.columns([1.27, 1], gap="large")
with left:
    if sample_mode:
        image, reference, preview = demo_gallery()
    else:
        image, reference, preview = upload_photo(), None, None
with right:
    with st.container(border=True):
        show_result(image, reference, preview)

if sample_mode:
    st.caption("Nine examples selected from correctly classified test images for demonstration. "
               "They do not measure overall accuracy. Photos by S. Single, S. Iranmanesh and R. Raad, "
               "[RealWaste (2023)](https://doi.org/10.24432/C5SS4G), "
               "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Thumbnails resized for display.")
st.caption("Confidence is a model score. Check uncertain predictions manually. Uploaded photos are processed in memory. Avoid uploading sensitive photos.")
