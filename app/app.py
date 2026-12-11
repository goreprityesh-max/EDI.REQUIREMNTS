import html
import json

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Crop Health Analyser",
    page_icon="🌿",
    layout="centered",
)

# ---------- Styling ----------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=Source+Sans+3:wght@400;600&display=swap');

:root {
  --leaf: #1f3d2b;
  --leaf-soft: #2f5a40;
  --lime: #8db63c;
  --mist: #f1f5ec;
  --paper: #ffffff;
  --soil: #5a4632;
  --ok: #2e7d4f;
  --warn: #c98a0b;
  --bad: #b3412e;
  --line: #dbe4d0;
}

html, body, [class*="css"], .stApp { font-family: 'Source Sans 3', sans-serif; }
.stApp { background: var(--mist); }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; max-width: 760px; }

h1, h2, h3, .display { font-family: 'Bricolage Grotesque', sans-serif; color: var(--leaf); }

/* Hero */
.hero {
  background: var(--leaf);
  color: #fff;
  border-radius: 22px;
  padding: 2rem 1.8rem;
  position: relative;
  overflow: hidden;
  margin-bottom: 1.2rem;
}
.hero::after {
  content: "";
  position: absolute; right: -50px; top: -50px;
  width: 220px; height: 220px; border-radius: 50%;
  background: var(--lime); opacity: .18;
}
.hero h1 {
  color: #fff; font-weight: 800; font-size: 2.3rem;
  line-height: 1.1; margin: 0 0 .5rem 0; padding: 0;
}
.hero p { color: #d5e4c8; font-size: 1.05rem; margin: 0; max-width: 34ch; }
.hero .chips { margin-top: 1rem; }
.chip {
  display: inline-block; background: rgba(255,255,255,.12);
  color: #eaf3df; border-radius: 999px; padding: .25rem .8rem;
  font-size: .85rem; margin-right: .4rem;
}

/* Input area */
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
  background: var(--paper); border-radius: 999px; padding: .4rem 1.1rem;
  border: 1px solid var(--line); height: auto;
}
.stTabs [aria-selected="true"] { background: var(--leaf); color: #fff !important; border-color: var(--leaf); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
[data-testid="stFileUploader"] section, [data-testid="stCameraInput"] {
  border-radius: 16px;
}
[data-testid="stFileUploader"] section { background: var(--paper); border: 2px dashed var(--lime); }
.stButton > button, [data-testid="stCameraInputWebcamStyledBox"] + div button {
  border-radius: 999px;
}

/* Result cards */
.card {
  background: var(--paper); border: 1px solid var(--line);
  border-radius: 18px; padding: 1.2rem 1.3rem; margin-bottom: .9rem;
}
.status { border-left: 8px solid var(--ok); }
.status.bad { border-left-color: var(--bad); }
.status.warn { border-left-color: var(--warn); }
.status .crop { color: var(--soil); font-size: .95rem; margin: 0; }
.status .name {
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800;
  font-size: 1.7rem; color: var(--leaf); line-height: 1.15; margin: .1rem 0 .6rem 0;
}
.badge {
  display: inline-block; padding: .2rem .75rem; border-radius: 999px;
  font-weight: 600; font-size: .85rem; color: #fff; background: var(--ok);
}
.badge.bad { background: var(--bad); }
.badge.warn { background: var(--warn); }

.meter { background: #e7eddc; border-radius: 999px; height: 10px; overflow: hidden; margin-top: .8rem; }
.meter > span { display: block; height: 100%; background: var(--lime); border-radius: 999px; }
.meter-label { display: flex; justify-content: space-between; font-size: .85rem; color: var(--soil); margin-top: .35rem; }

.advice h4 { font-family: 'Bricolage Grotesque', sans-serif; color: var(--leaf); margin: 0 0 .3rem 0; font-size: 1.05rem; }
.advice p { margin: 0; color: #2b2b2b; line-height: 1.55; }
.advice.expert { background: #fff6e5; border-color: #f0d9a4; }
.advice.todo { border-top: 4px solid var(--lime); }

.alt { display: flex; align-items: center; gap: .6rem; margin: .35rem 0; font-size: .92rem; }
.alt .n { flex: 0 0 48%; color: #333; }
.alt .b { flex: 1; background: #e7eddc; border-radius: 999px; height: 8px; overflow: hidden; }
.alt .b > span { display: block; height: 100%; background: var(--leaf-soft); }
.alt .p { width: 3.2rem; text-align: right; color: var(--soil); }

.tips li { margin-bottom: .25rem; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------- Model & data ----------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("models/crop_model.keras")


@st.cache_data
def load_labels_and_advice():
    with open("models/labels.txt") as f:
        labels = f.read().splitlines()
    with open("app/advice.json") as f:
        advice = json.load(f)
    return labels, advice


model = load_model()
labels, advice = load_labels_and_advice()


def pretty(label: str):
    """'Tomato___Early_blight' -> ('Tomato', 'Early blight')"""
    parts = label.split("___")
    crop = parts[0].replace("_", " ")
    cond = parts[1].replace("_", " ") if len(parts) > 1 else ""
    return crop, cond


def esc(text: str) -> str:
    return html.escape(str(text))


# ---------- Header ----------
st.markdown(
    """
<div class="hero">
  <h1>Crop Health Analyser</h1>
  <p>Snap one leaf. Find out what's wrong and what to do next.</p>
  <div class="chips"><span class="chip">🍅 Tomato</span><span class="chip">🥔 Potato</span></div>
</div>
""",
    unsafe_allow_html=True,
)

with st.expander("Tips for a good photo"):
    st.markdown(
        """
<ul class="tips">
<li>Use daylight and avoid harsh shadows.</li>
<li>Fill the frame with a single leaf.</li>
<li>Keep the leaf flat and the photo in focus.</li>
<li>Include the spots or damage you're worried about.</li>
</ul>
""",
        unsafe_allow_html=True,
    )

# ---------- Input ----------
tab_cam, tab_up = st.tabs(["📷 Take a photo", "🖼️ Upload a photo"])
with tab_cam:
    cam_file = st.camera_input("Take a photo of a tomato or potato leaf", label_visibility="collapsed")
with tab_up:
    up_file = st.file_uploader(
        "Upload a photo", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
    )

file = cam_file or up_file

# ---------- Analysis ----------
if file is None:
    st.info("Take or upload a photo of a tomato or potato leaf to begin.")
else:
    img = Image.open(file).convert("RGB").resize((224, 224))

    with st.spinner("Analysing leaf..."):
        probs = model.predict(np.expand_dims(np.array(img), 0), verbose=0)[0]

    i = int(np.argmax(probs))
    conf = float(probs[i])

    st.markdown("### Result")
    col_img, col_res = st.columns([1, 1.4], gap="medium")

    with col_img:
        st.image(img, use_container_width=True, caption="Your leaf")

    with col_res:
        if conf < 0.60:
            st.markdown(
                """
<div class="card status warn">
  <p class="crop">Result unclear</p>
  <div class="name">Not sure yet</div>
  <span class="badge warn">Retake photo</span>
  <p style="margin-top:.8rem;color:#333;">Take the photo in good light, close to one leaf, and keep it in focus.</p>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            crop, cond = pretty(labels[i])
            healthy = "healthy" in labels[i].lower()
            cls = "" if healthy else "bad"
            badge = "Healthy" if healthy else "Disease detected"
            pct = round(conf * 100, 1)
            st.markdown(
                f"""
<div class="card status {cls}">
  <p class="crop">{esc(crop)}</p>
  <div class="name">{esc(cond)}</div>
  <span class="badge {cls}">{badge}</span>
  <div class="meter"><span style="width:{pct}%"></span></div>
  <div class="meter-label"><span>Confidence</span><span><b>{pct}%</b></span></div>
</div>
""",
                unsafe_allow_html=True,
            )

    if conf >= 0.60:
        a = advice.get(labels[i], {})
        if a.get("about"):
            st.markdown(
                f'<div class="card advice"><h4>About this</h4><p>{esc(a["about"])}</p></div>',
                unsafe_allow_html=True,
            )
        if a.get("do"):
            st.markdown(
                f'<div class="card advice todo"><h4>What to do</h4><p>{esc(a["do"])}</p></div>',
                unsafe_allow_html=True,
            )
        if a.get("see_expert"):
            st.markdown(
                f'<div class="card advice expert"><h4>See an expert</h4><p>{esc(a["see_expert"])}</p></div>',
                unsafe_allow_html=True,
            )

    # Other possibilities
    with st.expander("Other possibilities"):
        top = np.argsort(probs)[::-1][:3]
        rows = ""
        for k in top:
            c, d = pretty(labels[int(k)])
            p = float(probs[int(k)]) * 100
            rows += (
                f'<div class="alt"><div class="n">{esc(c)} - {esc(d)}</div>'
                f'<div class="b"><span style="width:{p:.1f}%"></span></div>'
                f'<div class="p">{p:.1f}%</div></div>'
            )
        st.markdown(rows, unsafe_allow_html=True)

st.caption("This tool gives guidance only. For serious outbreaks, check with a local agriculture expert.")
