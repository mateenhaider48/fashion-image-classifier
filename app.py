import streamlit as st
import tensorflow as tf
import numpy as np
import joblib
import time
import base64
from io import BytesIO
from datetime import datetime
from PIL import Image

# ============================================================= #
#                        PAGE CONFIG
# ============================================================= #
st.set_page_config(
    page_title="Fashion AI Studio",
    page_icon="🧵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================= #
#         CUSTOM CSS — refined, tasteful colorful theme
# ============================================================= #
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700;800&family=Inter:wght@400;500;600&display=swap');

:root{
    --ink:#1B2430;
    --muted:#5B6B79;
    --border: rgba(27,36,48,0.10);
    --surface:#FFFFFF;
    --bg-1:#0E3B43;
    --bg-2:#145C5A;
    --teal:#1F8A70;
    --teal-soft:#E6F5F0;
    --coral:#E9724C;
    --coral-soft:#FCEAE3;
    --gold:#D9A441;
    --gold-soft:#FBF1DD;
    --navy:#2E4374;
    --success:#1F8A70; --success-soft:#E6F5F0;
    --warn:#C77E1B; --warn-soft:#FBF0DD;
    --danger:#C1462F; --danger-soft:#FBE9E4;
    --radius:16px;
}

html, body, [class*="css"]{ font-family:'Inter', sans-serif; color: var(--ink); }
.display, .card-title, .hero-title, .brand, .sb-brand{ font-family:'Sora', sans-serif; }

/* ---------------- Background: deep teal, tasteful gradient ---------------- */
.stApp{
    background: linear-gradient(165deg, var(--bg-1) 0%, var(--bg-2) 45%, #1B5E52 100%);
    background-attachment: fixed;
}
#MainMenu{visibility:hidden;} footer{visibility:hidden;} header{visibility:hidden;}
div.block-container{ padding-top: 1.3rem; max-width: 1150px; }

/* ---------------- Top bar ---------------- */
.topbar{
    display:flex; align-items:center; justify-content:space-between;
    padding: 15px 24px;
    background: var(--surface);
    border-radius: var(--radius);
    margin-bottom: 20px;
    box-shadow: 0 12px 28px -16px rgba(0,0,0,0.4);
}
.brand{ display:flex; align-items:center; gap:11px; font-weight:700; font-size:17px; color:#000000 !important; }
.brand .logo{
    width:36px; height:36px; border-radius:10px;
    background: linear-gradient(135deg, var(--teal), var(--gold));
    display:flex; align-items:center; justify-content:center; font-size:17px;
}
.status-chip{
    display:flex; align-items:center; gap:7px; font-size:12.5px; font-weight:600;
    padding: 6px 13px; border-radius:999px; background: var(--success-soft); color: var(--success);
    border: 1px solid rgba(31,138,112,0.2);
}
.status-chip.off{ background: var(--danger-soft); color: var(--danger); border-color: rgba(193,70,47,0.2); }
.dot{ width:7px; height:7px; border-radius:50%; background: currentColor; }

/* ---------------- Hero ---------------- */
.hero{
    border-radius: var(--radius);
    padding: 32px 34px;
    margin-bottom: 20px;
    background: var(--surface);
    box-shadow: 0 14px 32px -16px rgba(0,0,0,0.35);
    border-left: 6px solid var(--gold);
}
.eyebrow{
    display:inline-block; font-size: 12px; font-weight: 700; letter-spacing: 1.2px; text-transform: uppercase;
    color: var(--teal); background: var(--teal-soft); padding: 5px 13px; border-radius: 999px; margin-bottom: 14px;
}
.hero-title{ font-size: 32px; font-weight: 800; color: var(--ink); margin: 0 0 10px 0; letter-spacing:-0.4px; }
.hero-sub{ font-size: 15px; color: var(--muted); max-width: 640px; line-height: 1.65; }

/* ---------------- Stat cards ---------------- */
.stat-card{
    background: var(--surface);
    border-radius: 14px;
    padding: 16px 18px;
    border-top: 3px solid var(--accent, var(--teal));
    box-shadow: 0 8px 20px -14px rgba(0,0,0,0.3);
}
.stat-label{ font-size: 11.5px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; margin-bottom: 6px; }
.stat-value{ font-size: 21px; font-weight: 800; color: var(--ink); }

/* ---------------- Section label ---------------- */
.section-label{
    font-size: 12.5px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase;
    color: #F0F4F3; margin: 26px 0 12px 2px; display:flex; align-items:center; gap:9px;
}
.section-label .num{
    width:22px; height:22px; border-radius:7px;
    background: var(--gold); color: var(--ink);
    font-size:11px; display:flex; align-items:center; justify-content:center; font-weight:800;
}

/* ---------------- Cards ---------------- */
.card{
    background: var(--surface);
    border-radius: var(--radius);
    padding: 24px;
    height: 100%;
    box-shadow: 0 14px 32px -16px rgba(0,0,0,0.35);
}
.card-title{ font-size: 16.5px; font-weight: 700; color: var(--ink); margin-bottom: 16px; display:flex; align-items:center; gap:8px; }

/* Native container-based card (for blocks containing real widgets like
   buttons/metrics/progress bars, which can't be embedded as raw HTML) */
div[class*="st-key-prediction_card"]{
    background: var(--surface);
    border-radius: var(--radius);
    padding: 24px;
    box-shadow: 0 14px 32px -16px rgba(0,0,0,0.35);
}

/* ---------------- Result panel ---------------- */
.result-panel{
    border-radius: 14px;
    padding: 22px;
    background: var(--teal-soft);
    border: 1px solid rgba(31,138,112,0.18);
    text-align:center;
    margin-bottom: 16px;
}
.result-eyebrow{ font-size: 11.5px; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; color: var(--muted); }
.result-label{ font-size: 26px; font-weight: 800; color: var(--ink); margin: 6px 0 10px 0; }
.conf-pill{ display:inline-block; padding: 5px 14px; border-radius: 999px; font-weight: 700; font-size: 13px; border: 1px solid transparent; }
.conf-high{ background: var(--success-soft); color: var(--success); border-color: rgba(31,138,112,0.2);}
.conf-mid{ background: var(--warn-soft); color: var(--warn); border-color: rgba(199,126,27,0.2);}
.conf-low{ background: var(--danger-soft); color: var(--danger); border-color: rgba(193,70,47,0.2);}

/* ---------------- Rank rows ---------------- */
.rank-row{ display:flex; align-items:center; justify-content: space-between; padding: 9px 2px 5px 2px; }
.rank-left{ display:flex; align-items:center; gap:9px; }
.rank-idx{
    width:21px; height:21px; border-radius:6px;
    background: var(--teal-soft); border: 1px solid rgba(31,138,112,0.2);
    font-size: 11px; font-weight: 700; color: var(--teal);
    display:flex; align-items:center; justify-content:center;
}
.rank-name{ font-weight: 600; color: #000000 !important; font-size: 14px; }
.rank-score{ font-weight: 700; color: #000000 !important; font-size: 13px; }

/* ---------------- Sidebar ---------------- */
section[data-testid="stSidebar"]{ background: #0C2E33; border-right: 1px solid #06181C; }
section[data-testid="stSidebar"] *{ color: #DCE9E6 !important; }
section[data-testid="stSidebar"] hr{ border-color: rgba(255,255,255,0.1); }
.sb-brand{ display:flex; align-items:center; gap:10px; font-weight:700; font-size:16px; margin-bottom: 4px; }
.sb-brand .logo{
    width:32px; height:32px; border-radius:9px;
    background: linear-gradient(135deg, var(--teal), var(--gold));
    display:flex; align-items:center; justify-content:center;
}
.sb-sub{ font-size: 12px; color: #8FB0AA !important; margin-bottom: 16px; }
.sb-block{
    background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.09);
    border-radius: 12px; padding: 14px 16px; margin-bottom: 14px;
}
.sb-title{ font-size: 11.5px; font-weight: 700; letter-spacing: 0.9px; text-transform: uppercase; color: var(--gold) !important; margin-bottom: 10px; }
.sb-row{ display:flex; justify-content: space-between; font-size: 13px; padding: 5px 0; border-bottom: 1px solid rgba(255,255,255,0.06); }
.sb-row:last-child{ border-bottom: none; }
.sb-row span:first-child{ color: #8FB0AA !important; }
.sb-row b{ color: #F0F4F3 !important; font-weight: 600; }

/* ---------------- Buttons ---------------- */
.stButton > button,
.stButton > button:hover,
.stButton > button:active,
.stButton > button:focus,
.stButton > button:focus:not(:active),
.stButton > button p{
    color: #FFFFFF !important;
}
.stButton > button{
    background: var(--teal) !important;
    border: 1px solid var(--teal) !important;
    border-radius: 10px;
    padding: 11px 0; font-weight: 700; font-size: 14.5px; transition: all 0.18s ease;
}
.stButton > button:hover,
.stButton > button:focus:not(:active){
    background: #0F5C4A !important;
    border-color: #0F5C4A !important;
    transform: translateY(-1px);
}
.stButton > button:active{
    background: #0A4137 !important;
    border-color: #0A4137 !important;
}
section[data-testid="stSidebar"] .stButton > button{
    background: rgba(255,255,255,0.09) !important;
    border: 1px solid rgba(255,255,255,0.25) !important;
}
section[data-testid="stSidebar"] .stButton > button:hover,
section[data-testid="stSidebar"] .stButton > button:focus:not(:active){
    background: rgba(255,255,255,0.22) !important;
    border-color: rgba(255,255,255,0.4) !important;
}
section[data-testid="stSidebar"] .stButton > button:active{
    background: rgba(255,255,255,0.30) !important;
}

/* ---------------- File uploader ---------------- */
[data-testid="stFileUploaderDropzone"]{
    background: var(--surface); border: 1.5px dashed var(--teal); border-radius: 12px;
}
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploaderDropzone"] button:hover,
[data-testid="stFileUploaderDropzone"] button:active,
[data-testid="stFileUploaderDropzone"] button:focus,
[data-testid="stFileUploaderDropzone"] button:focus:not(:active),
[data-testid="stFileUploaderDropzone"] button p{
    color: #000000 !important;
    background: #FFFFFF !important;
    border: 1px solid var(--teal) !important;
}

/* ---------------- Progress ---------------- */
.stProgress > div > div{ background: linear-gradient(90deg, var(--teal), var(--gold)); border-radius: 6px; }

/* ---------------- Metric ---------------- */
[data-testid="stMetric"]{ background: var(--surface); padding: 12px 16px; border-radius: 12px; border: 1px solid var(--border); }
[data-testid="stMetricLabel"]{ color: #000000 !important; }
[data-testid="stMetricValue"]{ color: #000000 !important; }
[data-testid="stMetric"] * { color: #000000 !important; }

/* ---------------- Empty state ---------------- */
.empty-state{ text-align:center; padding: 54px 16px; color: var(--muted); }
.empty-state .icon{ font-size: 40px; margin-bottom: 8px; opacity: 0.75; }
.empty-state .msg{ font-size: 14px; font-weight: 500; }

/* ---------------- Footer ---------------- */
.app-footer{
    text-align:center; padding: 18px; margin-top: 26px;
    background: var(--surface); border-radius: var(--radius);
    color: var(--muted); font-size: 13px;
}
.app-footer b{ color: var(--teal); }
</style>
""", unsafe_allow_html=True)

# ============================================================= #
#                        LOAD MODEL
# ============================================================= #
@st.cache_resource(show_spinner=False)
def load_model():
    return tf.keras.models.load_model("fashion_mobilenetv2.keras")

@st.cache_resource(show_spinner=False)
def load_encoder():
    return joblib.load("label_encoder.pkl")

model_load_error = None
try:
    model = load_model()
    encoder = load_encoder()
except Exception as e:
    model, encoder = None, None
    model_load_error = str(e)

num_classes = len(encoder.classes_) if encoder is not None else "—"

def image_to_data_uri(img: Image.Image) -> str:
    """Encode a PIL image as a base64 data URI so it can be embedded
    directly inside a raw HTML block (this is what makes it render
    truly *inside* the .card div, instead of as a separate sibling
    element outside it)."""
    buf = BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{encoded}"

# ============================================================= #
#                        SESSION STATE
# ============================================================= #
if "history" not in st.session_state:
    st.session_state.history = []

# ============================================================= #
#                        SIDEBAR
# ============================================================= #
with st.sidebar:
    st.markdown("""
    <div class="sb-brand"><div class="logo">🧵</div> Fashion AI Studio</div>
    <div class="sb-sub">Computer vision classifier console</div>
    """, unsafe_allow_html=True)
    st.markdown("<hr/>", unsafe_allow_html=True)

    st.markdown('<div class="sb-block">', unsafe_allow_html=True)
    st.markdown('<div class="sb-title">Model Specification</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="sb-row"><span>Backbone</span><b>MobileNetV2</b></div>
    <div class="sb-row"><span>Technique</span><b>Transfer Learning</b></div>
    <div class="sb-row"><span>Framework</span><b>TF / Keras</b></div>
    <div class="sb-row"><span>Input size</span><b>224 × 224</b></div>
    <div class="sb-row"><span>Classes</span><b>{num_classes}</b></div>
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="sb-block">', unsafe_allow_html=True)
    st.markdown('<div class="sb-title">System Status</div>', unsafe_allow_html=True)
    if model is not None:
        st.markdown("""
        <div class="sb-row"><span>Model weights</span><b>✅ Loaded</b></div>
        <div class="sb-row"><span>Label encoder</span><b>✅ Loaded</b></div>
        <div class="sb-row"><span>Engine</span><b>✅ Ready</b></div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="sb-row"><span>Model weights</span><b>❌ Missing</b></div>', unsafe_allow_html=True)
        st.caption("Place `fashion_mobilenetv2.keras` and `label_encoder.pkl` in the app directory.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="sb-block">', unsafe_allow_html=True)
    st.markdown('<div class="sb-title">Session Analytics</div>', unsafe_allow_html=True)
    avg_conf = np.mean([h["confidence"] for h in st.session_state.history]) if st.session_state.history else 0
    st.markdown(f"""
    <div class="sb-row"><span>Predictions run</span><b>{len(st.session_state.history)}</b></div>
    <div class="sb-row"><span>Avg. confidence</span><b>{avg_conf:.1f}%</b></div>
    """, unsafe_allow_html=True)
    if st.session_state.history:
        if st.button("Clear session history", use_container_width=True):
            st.session_state.history = []
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<hr/>", unsafe_allow_html=True)
    st.caption("v5.0 · Streamlit · TensorFlow · MobileNetV2")

# ============================================================= #
#                        TOP BAR
# ============================================================= #
status_ok = model is not None
st.markdown(f"""
<div class="topbar">
    <div class="brand"><div class="logo">🧵</div> Fashion AI Studio</div>
    <div class="status-chip {'off' if not status_ok else ''}">
        <span class="dot"></span> {"Model Online" if status_ok else "Model Offline"}
    </div>
</div>
""", unsafe_allow_html=True)

# ============================================================= #
#                        HERO
# ============================================================= #
st.markdown("""
<div class="hero">
    <span class="eyebrow">Computer Vision</span>
    <p class="hero-title">Fashion Article Classifier</p>
    <p class="hero-sub">
        Upload a product photo and the MobileNetV2 vision model will identify the
        article type in milliseconds, complete with confidence scoring and a
        ranked breakdown of the top candidate classes.
    </p>
</div>
""", unsafe_allow_html=True)

if model_load_error:
    st.error(f"Could not load model files — {model_load_error}")

# ---------------- Stat strip ---------------- #
s1, s2, s3, s4 = st.columns(4)
with s1:
    st.markdown('<div class="stat-card" style="--accent:#1F8A70;"><div class="stat-label">Architecture</div><div class="stat-value">MobileNetV2</div></div>', unsafe_allow_html=True)
with s2:
    st.markdown(f'<div class="stat-card" style="--accent:#D9A441;"><div class="stat-label">Classes</div><div class="stat-value">{num_classes}</div></div>', unsafe_allow_html=True)
with s3:
    st.markdown('<div class="stat-card" style="--accent:#E9724C;"><div class="stat-label">Input Size</div><div class="stat-value">224×224</div></div>', unsafe_allow_html=True)
with s4:
    st.markdown(f'<div class="stat-card" style="--accent:#2E4374;"><div class="stat-label">Predictions Run</div><div class="stat-value">{len(st.session_state.history)}</div></div>', unsafe_allow_html=True)

# ============================================================= #
#                        UPLOAD SECTION
# ============================================================= #
st.markdown('<div class="section-label"><span class="num">1</span> Upload Image</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader(
    "Drag and drop a fashion image, or browse files",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

st.markdown('<div class="section-label"><span class="num">2</span> Review &amp; Classify</div>', unsafe_allow_html=True)
col1, col2 = st.columns([1, 1], gap="large")

# ---------------- LEFT: IMAGE PREVIEW ---------------- #
with col1:
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        data_uri = image_to_data_uri(image)
        st.markdown(f"""
        <div class="card">
            <div class="card-title">🖼️ Image Preview</div>
            <img src="{data_uri}" style="width:100%; border-radius:12px; display:block;" />
            <p style="margin-top:10px; font-size:12.5px; color:var(--muted);">
                {uploaded_file.name} • {image.size[0]}×{image.size[1]}px • {uploaded_file.size/1024:.0f} KB
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="card">
            <div class="card-title">🖼️ Image Preview</div>
            <div class="empty-state">
                <div class="icon">🧥</div>
                <div class="msg">No image uploaded yet</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ---------------- RIGHT: PREDICTION ---------------- #
with col2:
    with st.container(key="prediction_card"):
        st.markdown('<div class="card-title">🤖 Model Prediction</div>', unsafe_allow_html=True)

        if uploaded_file and model is not None:
            predict_clicked = st.button("Run Classification", use_container_width=True)

            if predict_clicked:
                with st.spinner("Running inference..."):
                    img = image.resize((224, 224))
                    img = np.array(img) / 255.0
                    img = np.expand_dims(img, axis=0)
                    t0 = time.time()
                    prediction = model.predict(img, verbose=0)
                    elapsed = time.time() - t0

                confidence = float(np.max(prediction)) * 100
                index = np.argmax(prediction)
                label = encoder.inverse_transform([index])[0]
                conf_class = "conf-high" if confidence >= 75 else ("conf-mid" if confidence >= 45 else "conf-low")

                st.markdown(f"""
                <div class="result-panel">
                    <div class="result-eyebrow">Predicted Article Type</div>
                    <div class="result-label">{label}</div>
                    <span class="conf-pill {conf_class}">{confidence:.2f}% confidence</span>
                </div>
                """, unsafe_allow_html=True)

                m1, m2 = st.columns(2)
                m1.metric("Confidence", f"{confidence:.2f}%")
                m2.metric("Inference Time", f"{elapsed*1000:.0f} ms")

                st.session_state.history.append({
                    "label": label,
                    "confidence": confidence,
                    "time": datetime.now().strftime("%H:%M:%S"),
                })

                st.markdown("<br/>", unsafe_allow_html=True)
                st.markdown("**Top 5 Candidate Classes**")

                top5 = np.argsort(prediction[0])[::-1][:5]
                for rank, i in enumerate(top5, start=1):
                    name = encoder.inverse_transform([i])[0]
                    score = float(prediction[0][i]) * 100
                    st.markdown(f"""
                    <div class="rank-row">
                        <div class="rank-left">
                            <span class="rank-idx">{rank}</span>
                            <span class="rank-name">{name}</span>
                        </div>
                        <span class="rank-score">{score:.2f}%</span>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(min(score / 100, 1.0))

        elif uploaded_file and model is None:
            st.warning("Model files are unavailable — classification is disabled.")
        else:
            st.markdown("""
            <div class="empty-state">
                <div class="icon">⚡</div>
                <div class="msg">Upload an image to run a prediction</div>
            </div>
            """, unsafe_allow_html=True)

# ============================================================= #
#                        HISTORY
# ============================================================= #
if st.session_state.history:
    st.markdown(
        '<div class="section-label"><span class="num">3</span> Recent Predictions</div>',
        unsafe_allow_html=True
    )

    rows_html = "".join(
        f"""
        <div class="rank-row">
            <div class="rank-left">
                <span class="rank-idx">🏷️</span>
                <span class="rank-name">{item['label']}</span>
            </div>
            <span class="rank-score">
                {item['confidence']:.2f}% · {item['time']}
            </span>
        </div>
        """
        for item in reversed(st.session_state.history[-6:])
    )

    st.markdown(
        f"""
        <div class="card">
            {rows_html}
        </div>
        """,
        unsafe_allow_html=True
    )
    

# ============================================================= #
#                        FOOTER
# ============================================================= #
st.markdown("""
<div class="app-footer">
    Fashion AI Studio &nbsp;•&nbsp; Built with <b>Streamlit</b>, <b>TensorFlow</b> &amp; <b>MobileNetV2</b>
</div>
""", unsafe_allow_html=True)