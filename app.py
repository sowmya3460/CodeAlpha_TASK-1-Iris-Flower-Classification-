import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Iris Classifier",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    model   = joblib.load("models/iris_model.pkl")
    encoder = joblib.load("models/label_encoder.pkl")
    return model, encoder

model, encoder = load_model()

# ─────────────────────────────────────────────
# SPECIES META
# ─────────────────────────────────────────────
SPECIES_META = {
    "Iris-setosa": {
        "emoji": "🌷",
        "color": "#E8929A",
        "bg":    "#FFF0F3",
        "border":"#F4C2C7",
        "label": "Iris Setosa",
        "traits": ["Smallest petals", "Easiest to identify", "Arctic & alpine native"],
        "image": "assets/setosa.jpg"
    },
    "Iris-versicolor": {
        "emoji": "🌿",
        "color": "#5BA8A0",
        "bg":    "#EFF9F8",
        "border":"#A8D8D4",
        "label": "Iris Versicolor",
        "traits": ["Medium sized petals", "Purple-blue flowers", "Overlaps with virginica"],
        "image": "assets/versicolor.jpg"
    },
    "Iris-virginica": {
        "emoji": "💜",
        "color": "#9575CD",
        "bg":    "#F5F0FF",
        "border":"#C5B3E6",
        "label": "Iris Virginica",
        "traits": ["Largest petals", "Tallest plant", "Eastern North America"],
        "image": "assets/virginica.jpg"
    },
}

BAR_COLORS = {
    "Iris-setosa":     "#F4A7B0",
    "Iris-versicolor": "#80CBC4",
    "Iris-virginica":  "#B39DDB",
}

# ─────────────────────────────────────────────
# CSS  — only self-contained blocks, no wrappers around st widgets
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── base ── */
.stApp { background: #F8F5FF; }
.block-container { padding: 2.2rem 2.8rem 4rem; max-width: 1080px; }

/* ── hero ── */
.hero {
    background: linear-gradient(135deg, #EDE7F6 0%, #FCE4EC 55%, #E8F5E9 100%);
    border-radius: 22px;
    padding: 44px 40px 40px;
    margin-bottom: 2.4rem;
    position: relative;
    overflow: hidden;
}
.hero-deco {
    position: absolute; right: 36px; top: 10px;
    font-size: 130px; opacity: 0.15; line-height: 1;
    pointer-events: none;
}
.hero-eyebrow {
    font-size: 11px; font-weight: 700; letter-spacing: 0.18em;
    text-transform: uppercase; color: #9575CD; margin-bottom: 10px;
}
.hero-title {
    font-size: 38px; font-weight: 800; color: #37474F;
    line-height: 1.15; margin: 0 0 12px;
}
.hero-sub {
    font-size: 15px; color: #607D8B;
    max-width: 500px; line-height: 1.65;
}

/* ── section titles ── */
.sec-eye {
    font-size: 11px; font-weight: 700; letter-spacing: 0.18em;
    text-transform: uppercase; color: #9575CD; margin-bottom: 4px;
}
.sec-head {
    font-size: 20px; font-weight: 700; color: #37474F; margin: 0 0 18px;
}

/* ── slider group label ── */
.group-label {
    font-size: 12px; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: #9575CD;
    margin-bottom: 6px; padding-bottom: 6px;
    border-bottom: 2px solid #EDE7F6;
}

/* ── result banner ── */
.result-wrap {
    border-radius: 20px;
    padding: 28px 30px 22px;
    margin-bottom: 1.8rem;
}
.res-eyebrow {
    font-size: 11px; font-weight: 700; letter-spacing: 0.16em;
    text-transform: uppercase; opacity: 0.65; margin-bottom: 6px;
}
.res-name {
    font-size: 30px; font-weight: 800; margin: 0 0 6px; line-height: 1.1;
}
.res-conf { font-size: 14px; font-weight: 500; opacity: 0.7; margin-bottom: 12px; }
.conf-bar-track {
    background: rgba(0,0,0,0.08);
    border-radius: 99px; height: 8px;
    overflow: hidden; margin-bottom: 16px;
}
.conf-bar-fill {
    height: 100%; border-radius: 99px;
    transition: width 0.5s ease;
}
.chip-row { display: flex; flex-wrap: wrap; gap: 7px; }
.chip {
    background: rgba(255,255,255,0.7);
    border: 1.5px solid rgba(0,0,0,0.09);
    border-radius: 99px; font-size: 12px; font-weight: 500;
    padding: 4px 13px; color: #37474F;
}

/* ── stat cards ── */
.stat-grid { display: flex; gap: 14px; margin-bottom: 2rem; }
.stat-card {
    flex: 1; background: white;
    border: 1.5px solid #EDE7F6;
    border-radius: 16px; padding: 18px 16px 14px;
    text-align: center;
    box-shadow: 0 2px 10px rgba(149,117,205,0.07);
}
.stat-val {
    font-size: 26px; font-weight: 800; color: #9575CD;
}
.stat-lbl {
    font-size: 11px; color: #90A4AE; font-weight: 600;
    letter-spacing: 0.08em; text-transform: uppercase; margin-top: 3px;
}

/* ── divider ── */
.petal-div {
    text-align: center; color: #D1C4E9;
    font-size: 18px; letter-spacing: 12px;
    margin: 2rem 0 1.8rem;
}

/* ── predict button ── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #CE93D8 0%, #F48FB1 100%) !important;
    color: white !important; border: none !important;
    border-radius: 14px !important; font-size: 16px !important;
    font-weight: 700 !important; padding: 14px 0 !important;
    box-shadow: 0 4px 18px rgba(244,143,177,0.38) !important;
    transition: opacity 0.2s, transform 0.15s !important;
    letter-spacing: 0.02em !important;
}
div[data-testid="stButton"] > button:hover {
    opacity: 0.91 !important; transform: translateY(-1px) !important;
}

/* ── model info card ── */
.info-card {
    background: white; border: 1.5px solid #EDE7F6;
    border-radius: 16px; padding: 22px 24px;
    box-shadow: 0 2px 10px rgba(149,117,205,0.06);
}
.info-card h5 {
    font-size: 12px; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: #9575CD; margin: 0 0 12px;
}
.info-card ul { margin: 0; padding-left: 18px; }
.info-card li { font-size: 14px; color: #546E7A; margin-bottom: 5px; }

/* ── footer ── */
.footer {
    text-align: center; font-size: 12px; color: #B0BEC5;
    padding-top: 2.5rem; letter-spacing: 0.04em;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-deco">🌸</div>
  <div class="hero-title">Iris Flower Classifier</div>
  <div class="hero-sub">
    Enter four simple measurements and instantly identify the iris species 
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# INPUT SECTION
# ─────────────────────────────────────────────

col_l, col_r = st.columns(2, gap="large")

with col_l:
    st.markdown('<div class="group-label">🌿 Sepal</div>', unsafe_allow_html=True)
    sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.1, 0.1)
    sepal_width  = st.slider("Sepal Width (cm)",  2.0, 5.0, 3.5, 0.1)

with col_r:
    st.markdown('<div class="group-label">🌸 Petal</div>', unsafe_allow_html=True)
    petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 1.4, 0.1)
    petal_width  = st.slider("Petal Width (cm)",  0.1, 3.0, 0.2, 0.1)

st.write("")
predict_btn = st.button("🔍  Identify Species", use_container_width=True)

# ─────────────────────────────────────────────
# PREDICTION OUTPUT
# ─────────────────────────────────────────────
if predict_btn:
    input_data    = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    pred_encoded  = model.predict(input_data)[0]
    species       = encoder.inverse_transform([pred_encoded])[0]
    probabilities = model.predict_proba(input_data)[0]
    confidence    = probabilities.max() * 100

    meta = SPECIES_META[species]

    st.markdown('<div class="petal-div">✦ ✦ ✦</div>', unsafe_allow_html=True)

    # ── result banner (pure HTML, no widgets inside) ──
    chips = "".join(f'<span class="chip">{t}</span>' for t in meta["traits"])
    st.markdown(f"""
    <div class="result-wrap" style="background:{meta['bg']}; border:2px solid {meta['border']};">
      <div style="display:flex; align-items:flex-start; gap:18px;">
        <div style="font-size:56px; line-height:1; margin-top:2px;">{meta['emoji']}</div>
        <div style="flex:1;">
          <div class="res-eyebrow" style="color:{meta['color']};">Predicted Species</div>
          <div class="res-name" style="color:{meta['color']};">{meta['label']}</div>
          <div class="res-conf">Confidence — <strong>{confidence:.1f}%</strong></div>
          <div class="conf-bar-track">
            <div class="conf-bar-fill"
                 style="width:{confidence:.1f}%; background:{meta['color']};"></div>
          </div>
          <div class="chip-row">{chips}</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── image + chart ──
    img_col, chart_col = st.columns([1, 1.7], gap="large")

    with img_col:
        try:
            img = Image.open(meta["image"])
            st.image(img, use_container_width=True, caption=meta["label"])
        except Exception:
            st.info("Place the assets/ folder next to app.py")

    with chart_col:
        class_keys  = list(encoder.classes_)
        short_names = [c.replace("Iris-", "") for c in class_keys]
        bar_clrs    = [BAR_COLORS.get(c, "#D1C4E9") for c in class_keys]

        fig = go.Figure(go.Bar(
            x=short_names,
            y=probabilities * 100,
            marker_color=bar_clrs,
            text=[f"{p*100:.1f}%" for p in probabilities],
            textposition="outside",
            cliponaxis=False,
        ))
        fig.update_layout(
            title=dict(text="Probability Distribution", font=dict(size=14, color="#37474F"), x=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="sans-serif", color="#607D8B"),
            yaxis=dict(range=[0, 118], showgrid=True,
                       gridcolor="#F3E5F5", ticksuffix="%", gridwidth=1),
            xaxis=dict(showgrid=False),
            height=310,
            margin=dict(t=40, b=10, l=10, r=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── model stats ──
    st.markdown('<div class="petal-div">✦ ✦ ✦</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-eye">Model Info</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="stat-grid">
      <div class="stat-card"><div class="stat-val">100%</div><div class="stat-lbl">Test Accuracy</div></div>
      <div class="stat-card"><div class="stat-val">KNN</div><div class="stat-lbl">Algorithm</div></div>
      <div class="stat-card"><div class="stat-val">k = 3</div><div class="stat-lbl">Best K</div></div>
      <div class="stat-card"><div class="stat-val">150</div><div class="stat-lbl">Train Samples</div></div>
    </div>
    """, unsafe_allow_html=True)

    # ── info expander ──
    with st.expander("📋 About this model"):
        ic1, ic2 = st.columns(2, gap="large")
        with ic1:
            st.markdown("""
<div class="info-card">
<h5>Algorithms Compared</h5>
<ul>
  <li>Logistic Regression</li>
  <li><strong>K-Nearest Neighbors</strong> ✅ selected</li>
  <li>Decision Tree</li>
  <li>Random Forest</li>
</ul>
<p style="font-size:13px;color:#90A4AE;margin-top:12px;">
Selected on highest test-set accuracy after manual k-search (k = 1–20).
</p>
</div>""", unsafe_allow_html=True)
        with ic2:
            st.markdown("""
<div class="info-card">
<h5>Dataset — Fisher's Iris (1936)</h5>
<ul>
  <li>150 samples · 4 features · 3 classes</li>
  <li>Balanced: 50 samples per species</li>
  <li>Features: sepal & petal length / width</li>
</ul>
<p style="font-size:13px;color:#90A4AE;margin-top:12px;">
A benchmark dataset used worldwide in pattern recognition research.
</p>
</div>""", unsafe_allow_html=True)

