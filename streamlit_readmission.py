"""
SISA + BERT — Streamlit Frontend
==================================
Pages:
  1. Classify  — enter patient params -> ensemble prediction
  2. Unlearn   — enter encounter_id -> SISA purge with proof
  3. Status    — Merkle root + shard health
"""

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import base64
import requests
import io

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
CLASSIFY_URL = st.secrets.get("CLASSIFY_URL", "https://shezwandosa67--sisa-classify.modal.run")
UNLEARN_URL  = st.secrets.get("UNLEARN_URL",  "https://shezwandosa67--sisa-unlearn.modal.run")
STATUS_URL   = st.secrets.get("STATUS_URL",   "https://shezwandosa67--sisa-status.modal.run")
TRAIN_URL    = st.secrets.get("TRAIN_URL",    "https://shezwandosa67--sisa-train.modal.run")
VERIFY_URL   = st.secrets.get("VERIFY_URL",   "https://shezwandosa67--sisa-verify.modal.run")

st.set_page_config(
    page_title="SISA-BERT — Diabetic Readmission",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400;12..96,600;12..96,700;12..96,800&family=Instrument+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">

<style>
:root {
    --bg:        #040a14;
    --surface:   rgba(7,14,32,0.85);
    --surface2:  rgba(9,18,42,0.75);
    --border:    rgba(25,50,100,0.5);
    --border2:   rgba(40,75,155,0.6);
    --accent:    #00e8c8;
    --accent2:   #5b6ef5;
    --danger:    #ff3d6b;
    --warn:      #f5a623;
    --text:      #d4e8f8;
    --muted:     #3a5570;
    --font-head: 'Bricolage Grotesque', sans-serif;
    --font-body: 'Instrument Sans', sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
}

*, *::before, *::after { box-sizing: border-box; margin: 0; }

html, body {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--font-body) !important;
}

#MainMenu, footer, header,
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"]
{ display: none !important; visibility: hidden !important; }

[data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    font-family: var(--font-body) !important;
}

/* Animated background orbs */
[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed; inset: 0; z-index: 0;
    pointer-events: none;
    background:
        radial-gradient(ellipse 70% 55% at 12% 8%,  rgba(0,232,200,0.11) 0%, transparent 58%),
        radial-gradient(ellipse 60% 50% at 88% 92%,  rgba(91,110,245,0.12) 0%, transparent 58%),
        radial-gradient(ellipse 45% 35% at 50% 50%,  rgba(0,232,200,0.04) 0%, transparent 65%),
        radial-gradient(ellipse 35% 28% at 78% 12%,  rgba(91,110,245,0.07) 0%, transparent 55%),
        radial-gradient(ellipse 25% 20% at 20% 80%,  rgba(0,232,200,0.05) 0%, transparent 55%);
    animation: orbDrift 30s ease-in-out infinite alternate;
}
@keyframes orbDrift {
    0%   { transform: scale(1)    translate(0%,   0%);  }
    25%  { transform: scale(1.04) translate(2%,  2.5%); }
    50%  { transform: scale(1.02) translate(-1.5%, 1%); }
    75%  { transform: scale(1.05) translate(1%, -2%);   }
    100% { transform: scale(1)    translate(0.5%,-1.5%);}
}

/* Grid overlay */
[data-testid="stAppViewContainer"]::after {
    content: "";
    position: fixed; inset: 0; z-index: 0;
    pointer-events: none;
    background-image:
        linear-gradient(rgba(0,232,200,0.016) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,232,200,0.016) 1px, transparent 1px);
    background-size: 52px 52px;
}

[data-testid="stAppViewContainer"] > * { position: relative; z-index: 1; }

/* Navbar */
.sisa-nav {
    position: sticky; top: 0; z-index: 999;
    display: flex; align-items: center; gap: 16px;
    padding: 0 52px; height: 64px;
    background: rgba(4,10,20,0.88);
    backdrop-filter: blur(28px) saturate(1.4);
    border-bottom: 1px solid rgba(0,232,200,0.10);
    box-shadow: 0 0 50px rgba(0,0,0,0.7), 0 1px 0 rgba(0,232,200,0.07);
    margin: -1rem -1rem 0;
    width: calc(100% + 2rem);
}
.sisa-nav-logo {
    font-family: var(--font-head);
    font-size: 21px; font-weight: 800;
    letter-spacing: -0.04em;
    color: var(--accent);
    text-shadow: 0 0 28px rgba(0,232,200,0.55), 0 0 60px rgba(0,232,200,0.22);
    white-space: nowrap;
}
.sisa-pulse {
    width: 8px; height: 8px; border-radius: 50%;
    background: var(--accent);
    box-shadow: 0 0 12px rgba(0,232,200,0.9), 0 0 24px rgba(0,232,200,0.4);
    flex-shrink: 0;
    animation: pulse 2.6s ease-in-out infinite;
}
@keyframes pulse {
    0%,100% { transform:scale(0.8); opacity:0.65; }
    50%      { transform:scale(1.2); opacity:1; }
}
.sisa-nav-tag {
    font-family: var(--font-mono);
    font-size: 10px; letter-spacing: 0.14em;
    text-transform: uppercase; color: var(--muted);
    border-left: 1px solid var(--border2);
    padding-left: 16px;
}

/* Main container */
[data-testid="stMainBlockContainer"] {
    padding: 0 52px 80px !important;
    max-width: 1100px !important;
    margin: 0 auto !important;
}

/* Section divider */
.section-sep {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border2), transparent);
    margin: 60px 0; border: none;
}

/* Section title */
.section-title { text-align: center; margin-bottom: 48px; }
.section-title h2 {
    font-family: var(--font-head);
    font-size: 42px; font-weight: 800;
    letter-spacing: -0.04em; line-height: 1.1;
    background: linear-gradient(110deg, var(--text) 0%, rgba(0,232,200,0.9) 55%, var(--accent2) 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin-bottom: 12px;
}
.section-title p {
    font-family: var(--font-body);
    font-size: 17px; color: var(--muted);
    line-height: 1.6; max-width: 560px; margin: 0 auto;
}

/* Glass card */
.glass {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 18px; padding: 28px 32px;
    backdrop-filter: blur(20px); margin-bottom: 18px;
    animation: fadeUp .45s ease both;
}
.glass-top-bar {
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
    border-radius: 18px 18px 0 0; margin: -28px -32px 22px; opacity: .55;
}
@keyframes fadeUp {
    from { opacity:0; transform:translateY(16px); }
    to   { opacity:1; transform:translateY(0); }
}

/* Inputs */
[data-testid="stTextInput"]  > div > div > input,
[data-testid="stTextArea"]   > div > div > textarea {
    background: var(--surface2) !important;
    border: 1.5px solid var(--border2) !important;
    border-radius: 10px !important; color: var(--text) !important;
    font-family: var(--font-mono) !important; font-size: 14px !important;
    padding: 12px 16px !important;
    transition: border-color .2s, box-shadow .2s !important;
    backdrop-filter: blur(10px) !important;
}
[data-testid="stTextInput"]  > div > div > input:focus,
[data-testid="stTextArea"]   > div > div > textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(0,232,200,.12), 0 0 28px rgba(0,232,200,.07) !important;
    outline: none !important;
}
[data-testid="stTextInput"] > label,
[data-testid="stTextArea"]  > label,
[data-testid="stSelectbox"] > label,
[data-testid="stSlider"]    > label,
[data-testid="stNumberInput"] > label {
    font-family: var(--font-mono) !important; font-size: 11px !important;
    font-weight: 600 !important; color: var(--muted) !important;
    letter-spacing: .12em !important; text-transform: uppercase !important;
}

/* Selectbox / number input */
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] > div > div > input {
    background: var(--surface2) !important;
    border: 1.5px solid var(--border2) !important;
    border-radius: 10px !important; color: var(--text) !important;
    font-family: var(--font-mono) !important; font-size: 14px !important;
}

/* Slider */
[data-testid="stSlider"] > div > div > div { background: var(--border2) !important; }
[data-testid="stSlider"] > div > div > div > div { background: var(--accent) !important; }

/* Buttons */
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, rgba(0,232,200,.12), rgba(91,110,245,.10)) !important;
    border: 1.5px solid rgba(0,232,200,.45) !important; color: var(--accent) !important;
    border-radius: 10px !important; font-family: var(--font-body) !important;
    font-weight: 700 !important; font-size: 15px !important;
    padding: 13px 32px !important; width: 100% !important;
    transition: all .25s !important; backdrop-filter: blur(8px) !important;
}
[data-testid="stButton"] > button:hover {
    background: linear-gradient(135deg, rgba(0,232,200,.24), rgba(91,110,245,.18)) !important;
    border-color: var(--accent) !important; color: #fff !important;
    box-shadow: 0 0 40px rgba(0,232,200,.28), 0 6px 28px rgba(0,0,0,.4) !important;
    transform: translateY(-2px) !important;
}
[data-testid="stButton"] > button:active { transform: translateY(0) !important; }

/* Radio (page nav) */
[data-testid="stRadio"] > div {
    background: var(--surface2) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 12px !important; padding: 6px !important;
    gap: 4px !important; display: flex !important;
}
[data-testid="stRadio"] > div > label {
    border-radius: 9px !important; padding: 10px 24px !important;
    font-family: var(--font-mono) !important; font-size: 12px !important;
    font-weight: 600 !important; letter-spacing: .08em !important;
    text-transform: uppercase !important; color: var(--muted) !important;
    transition: all .2s !important; cursor: pointer !important;
}
[data-testid="stRadio"] > div > label[data-checked="true"],
[data-testid="stRadio"] > div > label:has(input:checked) {
    background: rgba(0,232,200,.12) !important;
    color: var(--accent) !important;
    border: 1px solid rgba(0,232,200,.3) !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background: var(--surface) !important; border: 1px solid var(--border) !important;
    border-radius: 16px !important; padding: 22px !important;
    backdrop-filter: blur(20px) !important;
    transition: all .3s cubic-bezier(.175,.885,.32,1.275) !important;
    position: relative !important; overflow: hidden !important;
}
[data-testid="stMetric"]::before {
    content: ""; position: absolute; top:0; left:0; right:0; height:2px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    opacity: .55; border-radius: 16px 16px 0 0;
}
[data-testid="stMetric"]:hover {
    transform: translateY(-5px) !important;
    border-color: rgba(0,232,200,.35) !important;
    box-shadow: 0 20px 60px rgba(0,232,200,.10), 0 4px 16px rgba(0,0,0,.5) !important;
}
[data-testid="stMetricLabel"] {
    color: var(--muted) !important; font-size:11px !important;
    font-family: var(--font-mono) !important;
    letter-spacing:.14em !important; text-transform:uppercase !important;
}
[data-testid="stMetricValue"] {
    color: var(--text) !important; font-size:32px !important;
    font-weight:800 !important; font-family:var(--font-head) !important;
    letter-spacing:-0.03em !important;
}

/* Expander */
[data-testid="stExpander"] {
    border:1px solid var(--border) !important; border-radius:14px !important;
    background:var(--surface) !important; backdrop-filter:blur(14px) !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border) !important;
    border-radius: 12px !important; overflow: hidden !important;
}

/* Scrollbar */
::-webkit-scrollbar { width:5px; height:5px; }
::-webkit-scrollbar-track { background:transparent; }
::-webkit-scrollbar-thumb { background:var(--border2); border-radius:5px; }
::-webkit-scrollbar-thumb:hover { background:var(--muted); }

code, pre { font-family:var(--font-mono) !important; font-size:13px !important; }
hr { border-color:var(--border) !important; }

.field-label {
    font-family: var(--font-mono); font-size: 11px; font-weight: 600;
    letter-spacing: .14em; text-transform: uppercase;
    color: var(--muted); margin-bottom: 10px; display: block;
}
.hash-code {
    font-family: var(--font-mono); font-size: 12px; color: var(--accent);
    word-break: break-all; background: rgba(0,0,0,0.3);
    padding: 8px 12px; border-radius: 6px; border: 1px solid var(--border);
}
.cmp-card {
    background: var(--surface2); border: 1px solid var(--border2);
    border-radius: 12px; padding: 20px; text-align: center;
    backdrop-filter: blur(14px);
}
.big-num {
    font-family: var(--font-head); font-size: 40px; font-weight: 800;
    letter-spacing: -0.04em; line-height: 1; margin: 8px 0;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_local_dataset():
    try:
        df = pd.read_csv("diabetic_data.csv", on_bad_lines="skip", low_memory=False, nrows=10000)
        return df.replace("?", np.nan)
    except FileNotFoundError:
        return None


def call_post(url: str, payload: dict, timeout: int = 180) -> dict | None:
    try:
        r = requests.post(url, json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.Timeout:
        st.error("Request timed out. Modal cold-start can take ~30s — please retry.")
    except Exception as e:
        st.error(f"Backend error: {e}")
    return None


def call_get(url: str, timeout: int = 30) -> dict | None:
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Backend error: {e}")
    return None


def df_to_b64(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return base64.b64encode(buf.getvalue().encode()).decode()


def prob_bar(label: str, prob: float, is_winner: bool = False):
    pct    = min(max(prob, 0), 100)
    color  = "var(--accent)" if is_winner else "rgba(40,75,155,0.5)"
    glow   = "box-shadow:0 0 12px rgba(0,232,200,.4);" if is_winner else ""
    tcol   = "var(--text)" if is_winner else "var(--muted)"
    weight = "700" if is_winner else "400"
    tick   = " v" if is_winner else ""
    st.markdown(f"""
    <div style="margin-bottom:14px">
      <div style="display:flex;justify-content:space-between;font-family:var(--font-mono);
                  font-size:13px;font-weight:{weight};margin-bottom:6px;">
        <span style="color:{tcol}">{label}<span style="color:var(--accent);font-size:11px">{tick}</span></span>
        <span style="color:{'var(--accent)' if is_winner else 'var(--muted)'}">{pct:.1f}%</span>
      </div>
      <div style="background:rgba(25,45,85,.5);border-radius:6px;height:7px;overflow:hidden;">
        <div style="width:{pct}%;height:100%;background:{color};{glow}border-radius:6px;
                    transition:width 1.2s cubic-bezier(0.22,1,0.36,1);"></div>
      </div>
    </div>""", unsafe_allow_html=True)


LABEL_MAP = {
    "NO":   ("No Readmission",        "var(--accent)"),
    ">30":  ("Readmission > 30 Days", "var(--warn)"),
    "<30":  ("Readmission < 30 Days", "var(--danger)"),
}


# ══════════════════════════════════════════════════════════════════════════════
# NAVBAR
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="sisa-nav">
    <div class="sisa-pulse"></div>
    <div class="sisa-nav-logo">SISA-BERT</div>
    <div class="sisa-nav-tag">Diabetic Readmission · Machine Unlearning</div>
</div>
""", unsafe_allow_html=True)

# Background particle canvas
components.html("""
<style>
  #bg-canvas {
    position: fixed; top: 0; left: 0;
    width: 100vw; height: 100vh;
    pointer-events: none; z-index: 0; opacity: .4;
  }
</style>
<canvas id="bg-canvas"></canvas>
<script>
const canvas = document.getElementById('bg-canvas');
const ctx = canvas.getContext('2d');
canvas.width = window.innerWidth; canvas.height = window.innerHeight;
window.addEventListener('resize', () => {
  canvas.width = window.innerWidth; canvas.height = window.innerHeight;
});
const particles = Array.from({length: 50}, () => ({
  x: Math.random() * canvas.width, y: Math.random() * canvas.height,
  r: Math.random() * 1.6 + 0.4,
  dx: (Math.random() - 0.5) * 0.35, dy: (Math.random() - 0.5) * 0.35,
  opacity: Math.random() * 0.5 + 0.1,
  color: Math.random() > 0.5 ? '0,232,200' : '91,110,245'
}));
function draw() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  particles.forEach(p => {
    p.x += p.dx; p.y += p.dy;
    if (p.x < 0) p.x = canvas.width; if (p.x > canvas.width) p.x = 0;
    if (p.y < 0) p.y = canvas.height; if (p.y > canvas.height) p.y = 0;
    ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(${p.color},${p.opacity})`; ctx.fill();
    particles.forEach(q => {
      const d = Math.hypot(p.x - q.x, p.y - q.y);
      if (d < 110) {
        ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y);
        ctx.strokeStyle = `rgba(0,232,200,${0.06*(1-d/110)})`;
        ctx.lineWidth = 0.6; ctx.stroke();
      }
    });
  });
  requestAnimationFrame(draw);
}
draw();
</script>
""", height=0, scrolling=False)


# ══════════════════════════════════════════════════════════════════════════════
# HERO
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center;padding:72px 0 56px">
    <div style="font-family:var(--font-mono);font-size:12px;letter-spacing:.22em;
                text-transform:uppercase;color:var(--accent);margin-bottom:20px;opacity:.8">
        Sharded · Isolated · Sliced · Aggregated
    </div>
    <h1 style="font-family:var(--font-head);font-size:64px;font-weight:800;
               letter-spacing:-0.05em;line-height:1.05;margin-bottom:18px;
               background:linear-gradient(120deg,var(--text) 0%,rgba(0,232,200,.9) 50%,var(--accent2) 100%);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text">
        Diabetic Readmission<br>Prediction Console
    </h1>
    <p style="font-family:var(--font-body);font-size:19px;color:var(--muted);
              max-width:540px;margin:0 auto;line-height:1.65">
        DistilBERT ensemble over 5 SISA shards — classify patient records and
        selectively erase data without full retraining.
    </p>
    <div style="display:flex;justify-content:center;gap:14px;margin-top:36px;flex-wrap:wrap">
        <div style="background:rgba(0,232,200,.08);border:1px solid rgba(0,232,200,.22);
                    border-radius:10px;padding:12px 22px;font-family:var(--font-mono);
                    font-size:13px;color:var(--accent)">Classify Records</div>
        <div style="background:rgba(255,61,107,.07);border:1px solid rgba(255,61,107,.22);
                    border-radius:10px;padding:12px 22px;font-family:var(--font-mono);
                    font-size:13px;color:var(--danger)">Selective Unlearn</div>
        <div style="background:rgba(91,110,245,.08);border:1px solid rgba(91,110,245,.22);
                    border-radius:10px;padding:12px 22px;font-family:var(--font-mono);
                    font-size:13px;color:var(--accent2)">MIA Verification</div>
    </div>
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns([1.5, 1, 1.5])
with c2:
    if st.button("Train All Shards", key="train_btn"):
        with st.spinner("Dispatching training job to Modal (~20-40 min)…"):
            res = call_post(TRAIN_URL, {}, timeout=3600)
            if res and res.get("status") == "ok":
                st.success(f"Training complete. Merkle root: `{res['merkle_root'][:20]}…`")
            else:
                st.error("Training failed or timed out.")


# ══════════════════════════════════════════════════════════════════════════════
# NAVIGATION
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-sep"></div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns([1, 2, 1])
with c2:
    page = st.radio(
        "page",
        ["Classify", "Unlearn", "System Status"],
        horizontal=True,
        label_visibility="collapsed",
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: CLASSIFY
# ══════════════════════════════════════════════════════════════════════════════
if page == "Classify":
    st.markdown("""
    <div class="section-title">
        <h2>Patient Classification</h2>
        <p>Enter encounter parameters — the SISA ensemble returns readmission probabilities across 5 shards</p>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="glass"><div class="glass-top-bar"></div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<span class="field-label">Demographics</span>', unsafe_allow_html=True)
        age    = st.selectbox("Age Group", ["[40-50)", "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[0-10)", "[10-20)", "[20-30)", "[30-40)"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        race   = st.selectbox("Race / Ethnicity", ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"])

    with col2:
        st.markdown('<span class="field-label">Admission Details</span>', unsafe_allow_html=True)
        time_in_hospital = st.slider("Days in Hospital", 1, 14, 4)
        admission_type   = st.selectbox("Admission Type ID", [1, 2, 3, 4, 5, 6])
        discharge_disp   = st.selectbox("Discharge Disposition ID", [1, 2, 3, 4, 5, 6, 11, 18, 25])
        admission_source = st.selectbox("Admission Source ID", [1, 2, 4, 7, 8, 9])

    with col3:
        st.markdown('<span class="field-label">Clinical Measures</span>', unsafe_allow_html=True)
        num_lab      = st.number_input("Lab Procedures",  1, 132, 44)
        num_procs    = st.number_input("Procedures",      0, 6,   1)
        num_meds     = st.number_input("Medications",     1, 81,  15)
        num_diag     = st.number_input("No. Diagnoses",   1, 16,  8)
        a1c          = st.selectbox("A1C Result",    ["None", "Norm", ">7", ">8"])
        max_glu      = st.selectbox("Max Glu Serum", ["None", "Norm", ">200", ">300"])
        insulin      = st.selectbox("Insulin",       ["No", "Steady", "Up", "Down"])
        diabetes_med = st.selectbox("Diabetes Med",  ["Yes", "No"])
        change       = st.selectbox("Med Change",    ["No", "Ch"])

    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        run_btn = st.button("Run Ensemble Classification", key="run_clf")

    if run_btn:
        payload_df = pd.DataFrame([{
            "encounter_id":             0,
            "race":                     race,
            "gender":                   gender,
            "age":                      age,
            "admission_type_id":        admission_type,
            "discharge_disposition_id": discharge_disp,
            "admission_source_id":      admission_source,
            "time_in_hospital":         time_in_hospital,
            "num_lab_procedures":       num_lab,
            "num_procedures":           num_procs,
            "num_medications":          num_meds,
            "number_diagnoses":         num_diag,
            "max_glu_serum":            max_glu,
            "A1Cresult":                a1c,
            "insulin":                  insulin,
            "diabetesMed":              diabetes_med,
            "change":                   change,
            "number_outpatient": 0, "number_emergency": 0, "number_inpatient": 0,
            "weight": np.nan, "payer_code": np.nan, "medical_specialty": np.nan,
            "diag_1": np.nan, "diag_2": np.nan, "diag_3": np.nan,
            "metformin": "No", "repaglinide": "No", "nateglinide": "No",
            "chlorpropamide": "No", "glimepiride": "No", "acetohexamide": "No",
            "glipizide": "No", "glyburide": "No", "tolbutamide": "No",
            "pioglitazone": "No", "rosiglitazone": "No", "acarbose": "No",
            "miglitol": "No", "troglitazone": "No", "tolazamide": "No",
            "examide": "No", "citoglipton": "No",
            "glyburide-metformin": "No", "glipizide-metformin": "No",
            "glimepiride-pioglitazone": "No", "metformin-rosiglitazone": "No",
            "metformin-pioglitazone": "No",
        }])

        with st.spinner("Querying SISA ensemble — 5 shards…"):
            res = call_post(CLASSIFY_URL, {"csv_b64": df_to_b64(payload_df)})

        if res and res.get("status") == "ok":
            probs  = res["predictions"][0]["probabilities"]
            winner = max(probs, key=probs.get)

            st.markdown("<br>", unsafe_allow_html=True)
            rank_labels = ["Top Prediction", "Runner-up", "Third"]
            rank_colors = ["var(--accent)", "var(--accent2)", "var(--muted)"]
            sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
            top_cols = st.columns(3)
            for i, (lbl, conf) in enumerate(sorted_probs):
                full_label, _ = LABEL_MAP[lbl]
                is_top = i == 0
                with top_cols[i]:
                    st.markdown(f"""
                    <div style="background:var(--surface2);
                                border:1px solid {'rgba(0,232,200,.4)' if is_top else 'var(--border2)'};
                                border-radius:16px;padding:26px 18px;text-align:center;
                                backdrop-filter:blur(16px);
                                {'box-shadow:0 8px 40px rgba(0,232,200,.12)' if is_top else ''};
                                animation:fadeUp .45s ease {i*.1:.2f}s both">
                        <div style="font-family:var(--font-mono);font-size:10px;
                                    color:{rank_colors[i]};letter-spacing:.14em;
                                    text-transform:uppercase;margin-bottom:10px;font-weight:600">
                            {rank_labels[i]}
                        </div>
                        <div style="font-family:var(--font-head);font-size:16px;font-weight:700;
                                    color:var(--text);margin-bottom:12px">{full_label}</div>
                        <div style="font-family:var(--font-head);font-size:42px;font-weight:800;
                                    letter-spacing:-0.04em;
                                    color:{'var(--accent)' if is_top else 'var(--muted)'};
                                    {'text-shadow:0 0 28px rgba(0,232,200,.55)' if is_top else ''}">
                            {conf:.1f}%
                        </div>
                        <div style="font-family:var(--font-mono);font-size:11px;
                                    color:{'var(--accent)' if is_top else 'var(--muted)'};
                                    margin-top:8px;letter-spacing:.06em">
                            {'confirmed' if is_top else 'sub-threshold'}
                        </div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<span class="field-label" style="text-align:center;display:block">Probability Distribution</span>', unsafe_allow_html=True)
            prob_bar("No Readmission",        probs["NO"],   is_winner=(winner == "NO"))
            prob_bar("Readmission > 30 Days", probs[">30"],  is_winner=(winner == ">30"))
            prob_bar("Readmission < 30 Days", probs["<30"],  is_winner=(winner == "<30"))

            with st.expander("Raw API response"):
                st.json(res)

    


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: UNLEARN
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Unlearn":
    st.markdown("""
    <div class="section-title">
        <h2>Selective Unlearning</h2>
        <p>Provide encounter IDs to erase — SISA retrains only the affected shard, other shards untouched</p>
    </div>""", unsafe_allow_html=True)

    # Merkle root banner
    if "merkle_root" not in st.session_state:
        st.session_state["merkle_root"] = "Fetching…"
        status_res = call_get(STATUS_URL, timeout=20)
        if status_res:
            st.session_state["merkle_root"] = status_res.get("merkle_root") or "Not trained"

    root_placeholder = st.empty()

    def render_root_banner(root: str):
        display = root[:48] + "…" if root and len(root) > 48 else root
        root_placeholder.markdown(f"""
        <div style="background:var(--surface2);border:1px solid var(--border2);
                    border-radius:12px;padding:14px 22px;margin-bottom:24px;
                    display:flex;align-items:center;justify-content:space-between">
            <span style="font-family:var(--font-mono);font-size:11px;letter-spacing:.14em;
                         text-transform:uppercase;color:var(--muted)">System Merkle Root</span>
            <code style="color:var(--accent);background:rgba(0,0,0,0.3);padding:5px 12px;
                         border-radius:6px;border:1px solid var(--border);font-size:12px;
                         font-family:var(--font-mono)">{display}</code>
        </div>""", unsafe_allow_html=True)

    render_root_banner(st.session_state["merkle_root"])

    st.markdown("""
    <div style="background:rgba(255,61,107,.07);border:1px solid rgba(255,61,107,.25);
                border-radius:14px;padding:16px 22px;margin-bottom:24px;
                font-family:var(--font-body);font-size:15px;color:rgba(255,100,130,.9);line-height:1.7">
        <strong style="font-weight:700">Irreversible operation.</strong>
        The affected shard will be fully retrained on the remaining records.
    </div>""", unsafe_allow_html=True)

    local_df = load_local_dataset()
    if local_df is not None:
        st.markdown('<span class="field-label">Active Records — first 200 rows</span>', unsafe_allow_html=True)
        display_cols = ["encounter_id", "patient_nbr", "age", "gender", "race",
                        "time_in_hospital", "num_medications", "readmitted"]
        available = [c for c in display_cols if c in local_df.columns]
        st.dataframe(local_df[available].head(200), use_container_width=True, hide_index=True, height=240)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<span class="field-label">Encounter IDs to Purge</span>', unsafe_allow_html=True)
    ids_raw = st.text_area(
        "ids",
        placeholder="Enter one or more IDs, comma- or newline-separated\nE.g.: 2278392, 149190",
        height=120,
        label_visibility="collapsed",
    )

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        purge_btn = st.button("Execute Unlearning Protocol", key="purge_btn")

    if purge_btn:
        raw_parts  = ids_raw.replace(",", "\n").split()
        target_ids = [p.strip() for p in raw_parts if p.strip().isdigit()]
        if not target_ids:
            st.warning("Enter at least one valid numeric Encounter ID.")
            st.stop()

        before_probs_map = {}
        if local_df is not None:
            with st.spinner("Capturing pre-purge predictions…"):
                for eid in target_ids:
                    row_df = local_df[local_df["encounter_id"] == int(eid)]
                    if not row_df.empty:
                        res_b = call_post(CLASSIFY_URL, {"csv_b64": df_to_b64(row_df.head(1))})
                        if res_b and res_b.get("status") == "ok":
                            before_probs_map[eid] = res_b["predictions"][0]["probabilities"]

        hash_before = st.session_state["merkle_root"]

        with st.status("Executing SISA Unlearning…", expanded=True) as status_box:
            st.write(f"Targeting {len(target_ids)} encounter ID(s)…")
            st.write("Locating shards containing target records…")
            st.write("Retraining affected shards — others untouched…")
            unlearn_res = call_post(UNLEARN_URL, {"encounter_ids": target_ids}, timeout=3600)
            if unlearn_res and unlearn_res.get("status") == "ok":
                status_box.update(label="Unlearning Complete", state="complete", expanded=False)
            else:
                status_box.update(label="Unlearning Failed", state="error", expanded=True)
                st.stop()

        hash_after = unlearn_res.get("merkle_root_after", "N/A")
        st.session_state["merkle_root"] = hash_after
        render_root_banner(hash_after)

        shards_hit = unlearn_res.get("shards_retrained", [])
        st.markdown(f"""
        <div style="background:rgba(0,232,200,.08);border:1px solid rgba(0,232,200,.3);
                    border-radius:12px;padding:14px 22px;margin:16px 0;
                    display:flex;align-items:center;gap:10px">
            <span style="width:9px;height:9px;border-radius:50%;background:var(--accent);
                         box-shadow:0 0 8px var(--accent);display:inline-block;flex-shrink:0"></span>
            <span style="font-family:var(--font-body);font-size:16px;color:var(--accent);font-weight:600">
                Purge complete — {len(target_ids)} record(s) removed
            </span>
            <span style="margin-left:auto;font-family:var(--font-mono);font-size:13px;color:var(--muted)">
                Shards retrained: {shards_hit}
            </span>
        </div>""", unsafe_allow_html=True)

        # Proofs
        st.markdown('<div class="section-sep" style="margin:36px 0"></div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="section-title" style="margin-bottom:32px">
            <h2 style="font-size:32px">Unlearning Proofs</h2>
        </div>""", unsafe_allow_html=True)

        # 1. Merkle root
        st.markdown('<span class="field-label">1. Merkle Root Integrity</span>', unsafe_allow_html=True)
        mc1, mc2 = st.columns(2)
        with mc1:
            st.markdown(f"""
            <div class="cmp-card" style="border-top:3px solid var(--danger);">
              <div class="field-label">Pre-Purge Root</div>
              <div class="hash-code">{hash_before}</div>
            </div>""", unsafe_allow_html=True)
        with mc2:
            st.markdown(f"""
            <div class="cmp-card" style="border-top:3px solid var(--accent);background:rgba(0,232,200,.04);">
              <div class="field-label" style="color:var(--accent)">Post-Purge Root</div>
              <div class="hash-code" style="color:var(--accent)">{hash_after}</div>
            </div>""", unsafe_allow_html=True)

        # 2. Shard log
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<span class="field-label">2. Shard Retraining Log</span>', unsafe_allow_html=True)
        remaining = unlearn_res.get("remaining_records_in_shards", {})
        not_found = unlearn_res.get("not_found_ids", [])

        if not_found:
            st.warning(f"IDs not found in active index (may already be unlearned): {not_found}")

        if shards_hit:
            cols = st.columns(len(shards_hit))
            for i, s in enumerate(shards_hit):
                with cols[i]:
                    n = remaining.get(str(s), "?")
                    st.markdown(f"""
                    <div class="cmp-card" style="border-top:3px solid var(--accent);">
                      <div class="field-label">Shard {s}</div>
                      <div class="big-num" style="color:var(--accent)">{n}</div>
                      <div style="font-family:var(--font-mono);font-size:11px;color:var(--muted)">records remaining</div>
                    </div>""", unsafe_allow_html=True)

        # 3. MIA
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<span class="field-label">3. Membership Inference Attack — Formal Verification</span>', unsafe_allow_html=True)
        st.markdown("""
        <div style="background:var(--surface2);border:1px solid var(--border);border-radius:12px;
                    padding:14px 20px;margin-bottom:20px;font-family:var(--font-body);
                    font-size:14px;color:var(--muted);line-height:1.7">
            Computes cross-entropy loss of the retrained shard on the unlearned record and compares it
            against records still in the shard (member) and records the shard never saw (holdout).
            A forgotten record should look indistinguishable from a holdout.
        </div>""", unsafe_allow_html=True)

        for eid in target_ids:
            if not shards_hit:
                continue
            shard_id = shards_hit[0]
            st.markdown(f"""
            <div style="font-family:var(--font-mono);font-size:13px;color:var(--muted);margin-bottom:12px">
                Encounter ID: <strong style="color:var(--text)">{eid}</strong>
                &nbsp;·&nbsp; Shard: <strong style="color:var(--text)">{shard_id}</strong>
            </div>""", unsafe_allow_html=True)

            with st.spinner(f"Running MIA on encounter {eid}…"):
                mia_res = call_post(
                    VERIFY_URL,
                    {"encounter_id": int(eid), "shard_id": int(shard_id)},
                    timeout=180,
                )

            if not mia_res or mia_res.get("status") != "ok":
                st.error("MIA verification failed.")
                continue

            verdict      = mia_res["verdict"]
            forget_score = mia_res["forget_score"]
            t_loss       = mia_res["target_loss"]
            m_mean       = mia_res["member_mean"]
            m_std        = mia_res["member_std"]
            h_mean       = mia_res["holdout_mean"]
            h_std        = mia_res["holdout_std"]

            v_color  = "var(--accent)" if verdict == "FORGOTTEN" else "var(--danger)"
            fs_label = "Strong signal" if forget_score >= 0.75 else "Moderate signal" if forget_score >= 0.5 else "Weak signal"

            st.markdown(f"""
            <div style="background:var(--surface);border:1px solid {v_color}33;
                        border-radius:18px;padding:28px 32px;margin-bottom:20px;
                        backdrop-filter:blur(18px)">
                <div style="display:flex;align-items:flex-end;justify-content:space-between;margin-bottom:18px">
                    <div>
                        <div style="font-family:var(--font-mono);font-size:11px;color:var(--muted);
                                    letter-spacing:.14em;text-transform:uppercase;margin-bottom:8px">MIA Verdict</div>
                        <div style="font-family:var(--font-head);font-size:48px;font-weight:800;
                                    letter-spacing:-0.04em;line-height:1;color:{v_color};
                                    text-shadow:0 0 36px {v_color}55">{verdict}</div>
                        <div style="font-family:var(--font-body);font-size:14px;color:{v_color};
                                    margin-top:8px;font-weight:600">{fs_label}</div>
                    </div>
                    <div style="text-align:right;padding-bottom:10px">
                        <div style="font-family:var(--font-head);font-size:36px;font-weight:800;
                                    color:var(--text)">{forget_score:.2f}</div>
                        <div style="font-family:var(--font-mono);font-size:11px;color:var(--muted)">
                            forget score (>=0.5 = forgotten)
                        </div>
                    </div>
                </div>
                <div style="background:rgba(25,45,85,.5);border-radius:8px;height:8px;overflow:hidden">
                    <div style="width:{min(forget_score*100,100):.1f}%;height:100%;
                                background:linear-gradient(90deg,{v_color}aa,{v_color});
                                border-radius:8px;box-shadow:0 0 12px {v_color}66;
                                transition:width .8s cubic-bezier(.22,1,.36,1)"></div>
                </div>
            </div>""", unsafe_allow_html=True)

            lc1, lc2, lc3 = st.columns(3)
            groups = [
                ("Member Loss",  m_mean, m_std, "var(--danger)", "Records still IN shard — low loss expected"),
                ("Target Loss",  t_loss, None,  v_color,         "Unlearned record — should be high if forgotten"),
                ("Holdout Loss", h_mean, h_std, "var(--muted)",  "Records never seen by this shard — baseline"),
            ]
            for col, (title, val, std, color, tip) in zip([lc1, lc2, lc3], groups):
                with col:
                    std_line = f"<div style='font-family:var(--font-mono);font-size:11px;color:var(--muted)'>+/- {std:.4f}</div>" if std is not None else ""
                    st.markdown(f"""
                    <div class="cmp-card" style="border-top:3px solid {color};">
                      <div class="field-label">{title}</div>
                      <div class="big-num" style="color:{color};font-size:28px">{val:.4f}</div>
                      {std_line}
                    </div>""", unsafe_allow_html=True)
                    st.caption(tip)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<span class="field-label">Loss Number Line — target should sit near holdout</span>', unsafe_allow_html=True)
            lo  = min(m_mean, h_mean, t_loss) - 0.1
            hi  = max(m_mean, h_mean, t_loss) + 0.1
            rng = hi - lo + 1e-8

            def pct(v): return round((v - lo) / rng * 100, 1)

            st.markdown(f"""
            <div style="position:relative;height:52px;background:rgba(25,45,85,.5);
                        border-radius:10px;border:1px solid var(--border);margin:8px 0 18px">
              <div style="position:absolute;left:{pct(m_mean)}%;top:0;bottom:0;width:3px;
                          background:var(--danger);border-radius:2px"></div>
              <div style="position:absolute;left:{pct(m_mean)}%;top:5px;
                          font-family:var(--font-mono);font-size:9px;color:var(--danger);
                          white-space:nowrap;transform:translateX(-50%)">Member<br>{m_mean:.3f}</div>
              <div style="position:absolute;left:{pct(h_mean)}%;top:0;bottom:0;width:3px;
                          background:var(--muted);border-radius:2px"></div>
              <div style="position:absolute;left:{pct(h_mean)}%;top:5px;
                          font-family:var(--font-mono);font-size:9px;color:var(--muted);
                          white-space:nowrap;transform:translateX(-50%)">Holdout<br>{h_mean:.3f}</div>
              <div style="position:absolute;left:{pct(t_loss)}%;top:0;bottom:0;width:4px;
                          background:{v_color};border-radius:2px;box-shadow:0 0 10px {v_color}"></div>
              <div style="position:absolute;left:{pct(t_loss)}%;bottom:5px;
                          font-family:var(--font-mono);font-size:9px;color:{v_color};
                          white-space:nowrap;transform:translateX(-50%);font-weight:700">
                  Target<br>{t_loss:.3f}
              </div>
            </div>""", unsafe_allow_html=True)

            with st.expander("Raw MIA response"):
                st.json(mia_res)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: STATUS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "System Status":
    st.markdown("""
    <div class="section-title">
        <h2>System Status</h2>
        <p>Live view of SISA model health, Merkle root, and shard state</p>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        if st.button("Refresh Status", key="refresh_btn"):
            st.cache_data.clear()

    with st.spinner("Fetching system status…"):
        res = call_get(STATUS_URL, timeout=30)

    if res:
        status = res.get("status", "unknown")
        root   = res.get("merkle_root") or "N/A"
        total  = res.get("total_records", 0)
        shards = res.get("shard_status", {})
        healthy = sum(1 for v in shards.values() if v == "trained")
        total_s = len(shards)

        st.markdown("<br>", unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        with m1: st.metric("System State", status.upper())
        with m2: st.metric("Active Records", f"{total:,}")
        with m3: st.metric("Shards Healthy", f"{healthy}/{total_s}")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<span class="field-label">Merkle Root</span>', unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:var(--surface2);border:1px solid var(--border2);border-radius:12px;
                    padding:16px 20px;margin-bottom:6px">
            <div class="hash-code">{root}</div>
        </div>
        <div style="font-family:var(--font-mono);font-size:11px;color:var(--muted);margin-bottom:28px">
            SHA-256 Merkle tree over all 5 shard model weights — changes on every unlearning event.
        </div>""", unsafe_allow_html=True)

        st.markdown('<span class="field-label">Shard Health</span>', unsafe_allow_html=True)
        shard_cols = st.columns(5)
        for i, (name, state) in enumerate(shards.items()):
            ok = state == "trained"
            c  = "var(--accent)" if ok else "var(--danger)"
            with shard_cols[i % 5]:
                st.markdown(f"""
                <div style="background:{'linear-gradient(135deg,var(--accent),var(--accent2))' if ok else 'rgba(255,61,107,.12)'};
                            border:1px solid {c}44;border-radius:12px;padding:18px 12px;
                            text-align:center;margin-bottom:10px;
                            {'box-shadow:0 0 20px rgba(0,232,200,.2)' if ok else ''}">
                    <div style="font-family:var(--font-mono);font-size:11px;font-weight:800;
                                color:{'#030810' if ok else c};letter-spacing:.08em">{name}</div>
                    <div style="font-family:var(--font-body);font-size:12px;
                                color:{'#030810' if ok else c};margin-top:4px;font-weight:600">{state}</div>
                </div>""", unsafe_allow_html=True)

        with st.expander("Raw status JSON"):
            st.json(res)
    else:
        st.markdown("""
        <div style="background:rgba(255,61,107,.07);border:1px solid rgba(255,61,107,.25);
                    border-radius:14px;padding:20px 24px;font-family:var(--font-body);
                    font-size:15px;color:rgba(255,100,130,.9);line-height:1.8">
            Could not reach the Modal backend. Check your URLs in st.secrets or the CONFIG block.<br><br>
            <strong>Setup:</strong><br>
            1. Deploy: <code>modal deploy modal_backend.py</code><br>
            2. Add URLs to <code>.streamlit/secrets.toml</code>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center;padding:56px 0 24px;font-family:var(--font-mono);
            font-size:12px;color:var(--muted);letter-spacing:.08em">
    SISA-BERT &nbsp;·&nbsp; Sharded Isolated Sliced Aggregated &nbsp;·&nbsp; Machine Unlearning Console
</div>""", unsafe_allow_html=True)