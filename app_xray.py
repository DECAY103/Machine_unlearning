import io, base64, json, time, requests
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

# ── Config ────────────────────────────────────────────────────────────────────
def load_secrets():
    try:
        return {
            "classify": st.secrets["CLASSIFY_URL"],
            "unlearn":  st.secrets["UNLEARN_URL"],
            "accuracy": st.secrets["ACCURACY_URL"]
        }
    except (KeyError, FileNotFoundError):
        st.error("### ⚠️ Configuration Missing")
        st.info("""
            Please ensure your **Streamlit Secrets** are configured. 
            Add the following to your `.streamlit/secrets.toml` or your deployment dashboard:
            ```toml
            CLASSIFY_URL = "[https://your-org--sisa-unlearn-classify.modal.run](https://your-org--sisa-unlearn-classify.modal.run)"
            UNLEARN_URL  = "[https://your-org--sisa-unlearn-unlearn.modal.run](https://your-org--sisa-unlearn-unlearn.modal.run)"
            ACCURACY_URL = "[https://your-org--sisa-unlearn-accuracy.modal.run](https://your-org--sisa-unlearn-accuracy.modal.run)"
            ```
        """)
        st.stop()

URLS = load_secrets()
CLASSIFY_URL = URLS["classify"]
UNLEARN_URL  = URLS["unlearn"]
ACCURACY_URL = URLS["accuracy"]

LABELS = [
    "Atelectasis","Cardiomegaly","Effusion","Infiltration",
    "Mass","Nodule","Pneumonia","Pneumothorax",
    "Consolidation","Edema","Emphysema","Fibrosis",
    "Pleural_Thickening","Hernia","No Finding",
]

st.set_page_config(
    page_title="SISA — Machine Unlearning Console",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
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

/* ── Reset ─────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; margin: 0; }

html, body {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--font-body) !important;
}

/* ── Hide Streamlit chrome ─────────────────────── */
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

/* ── Animated background orbs ──────────────────── */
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

/* ── Navbar ────────────────────────────────────── */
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
    text-transform: uppercase;
    color: var(--muted);
    border-left: 1px solid var(--border2);
    padding-left: 16px;
}

/* ── Main container ────────────────────────────── */
[data-testid="stMainBlockContainer"] {
    padding: 0 52px 80px !important;
    max-width: 1100px !important;
    margin: 0 auto !important;
}

/* ── Section divider ───────────────────────────── */
.section-sep {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border2), transparent);
    margin: 60px 0;
    border: none;
}

/* ── Centered section title ────────────────────── */
.section-title {
    text-align: center;
    margin-bottom: 48px;
}
.section-title h2 {
    font-family: var(--font-head);
    font-size: 42px; font-weight: 800;
    letter-spacing: -0.04em; line-height: 1.1;
    background: linear-gradient(110deg, var(--text) 0%, rgba(0,232,200,0.9) 55%, var(--accent2) 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 12px;
}
.section-title p {
    font-family: var(--font-body);
    font-size: 17px; color: var(--muted);
    line-height: 1.6; max-width: 560px;
    margin: 0 auto;
}

/* ── Glass card ────────────────────────────────── */
.glass {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 28px 32px;
    backdrop-filter: blur(20px);
    margin-bottom: 18px;
    animation: fadeUp .45s ease both;
}
.glass-top-bar {
    height: 2px;
    background: linear-gradient(90deg, transparent, var(--accent), transparent);
    border-radius: 2px;
    margin: -28px -32px 22px;
    border-radius: 18px 18px 0 0;
    opacity: .55;
}
@keyframes fadeUp {
    from { opacity:0; transform:translateY(16px); }
    to   { opacity:1; transform:translateY(0); }
}

/* ── Inputs ────────────────────────────────────── */
[data-testid="stTextInput"]  > div > div > input,
[data-testid="stTextArea"]   > div > div > textarea {
    background: var(--surface2) !important;
    border: 1.5px solid var(--border2) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
    font-size: 14px !important;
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
[data-testid="stTextArea"]  > label {
    font-family: var(--font-mono) !important;
    font-size: 11px !important; font-weight: 600 !important;
    color: var(--muted) !important;
    letter-spacing: .12em !important;
    text-transform: uppercase !important;
}

/* ── File uploader ─────────────────────────────── */
[data-testid="stFileUploader"] {
    background: var(--surface2) !important;
    border: 2px dashed var(--border2) !important;
    border-radius: 14px !important;
    transition: all .25s !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--accent) !important;
    box-shadow: 0 0 36px rgba(0,232,200,.10), inset 0 0 24px rgba(0,232,200,.04) !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: transparent !important;
    padding: 24px !important;
}

/* ── Buttons ───────────────────────────────────── */
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, rgba(0,232,200,.12), rgba(91,110,245,.10)) !important;
    border: 1.5px solid rgba(0,232,200,.45) !important;
    color: var(--accent) !important;
    border-radius: 10px !important;
    font-family: var(--font-body) !important;
    font-weight: 700 !important; font-size: 16px !important;
    padding: 13px 32px !important;
    width: 100% !important;
    transition: all .25s !important;
    backdrop-filter: blur(8px) !important;
    letter-spacing: .01em !important;
}
[data-testid="stButton"] > button:hover {
    background: linear-gradient(135deg, rgba(0,232,200,.24), rgba(91,110,245,.18)) !important;
    border-color: var(--accent) !important; color: #fff !important;
    box-shadow: 0 0 40px rgba(0,232,200,.28), 0 6px 28px rgba(0,0,0,.4) !important;
    transform: translateY(-2px) !important;
}
[data-testid="stButton"] > button:active { transform: translateY(0) !important; }

/* ── Select / multiselect ──────────────────────── */
[data-testid="stSelectbox"]    > div > div,
[data-testid="stMultiSelect"]  > div > div {
    background: var(--surface2) !important;
    border: 1.5px solid var(--border2) !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    font-size: 14px !important;
}
[data-testid="stMultiSelect"] span[data-baseweb="tag"] {
    background: rgba(0,232,200,.15) !important;
    border: 1px solid rgba(0,232,200,.3) !important;
    color: var(--accent) !important;
    font-family: var(--font-mono) !important;
    font-size: 12px !important;
    border-radius: 6px !important;
}

/* ── Metrics ───────────────────────────────────── */
[data-testid="stMetric"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 22px !important;
    backdrop-filter: blur(20px) !important;
    transition: all .3s cubic-bezier(.175,.885,.32,1.275) !important;
    position: relative !important; overflow: hidden !important;
}
[data-testid="stMetric"]::before {
    content: "";
    position: absolute; top:0; left:0; right:0; height:2px;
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

/* ── Expander ──────────────────────────────────── */
[data-testid="stExpander"] {
    border:1px solid var(--border) !important;
    border-radius:14px !important;
    background:var(--surface) !important;
    backdrop-filter:blur(14px) !important;
}

/* ── Image ─────────────────────────────────────── */
[data-testid="stImage"] img { border-radius: 14px; }

/* ── Scrollbar ─────────────────────────────────── */
::-webkit-scrollbar { width:5px; height:5px; }
::-webkit-scrollbar-track { background:transparent; }
::-webkit-scrollbar-thumb { background:var(--border2); border-radius:5px; }
::-webkit-scrollbar-thumb:hover { background:var(--muted); }

/* ── Code ──────────────────────────────────────── */
code, pre { font-family:var(--font-mono) !important; font-size:13px !important; }
hr { border-color:var(--border) !important; }

/* ── Label helper ──────────────────────────────── */
.field-label {
    font-family: var(--font-mono);
    font-size: 11px; font-weight: 600;
    letter-spacing: .14em; text-transform: uppercase;
    color: var(--muted); margin-bottom: 10px;
    display: block;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def img_to_b64(f) -> str:
    return base64.b64encode(f.read()).decode()

def call_backend(url, payload, timeout=120):
    try:
        r = requests.post(url, json=payload, timeout=timeout)
        r.raise_for_status(); return r.json()
    except requests.exceptions.Timeout:
        st.error("Request timed out — Modal function may be cold-starting. Try again in ~15 s.")
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach endpoint. Check your Streamlit Secrets Configuration.")
    except requests.exceptions.HTTPError as e:
        code = e.response.status_code; body = e.response.text[:300]
        st.error(f"HTTP {code}: {body}")
    except Exception as e:
        st.error(f"Unexpected error: {e}")
    return None

def _conf_pct(v): return float(v.get("confidence_pct",0) if isinstance(v,dict) else v)
def _thresh_pct(v): return float(v.get("threshold_pct",50) if isinstance(v,dict) else 50)
def _predicted(v): return bool(v.get("predicted",False) if isinstance(v,dict) else False)

def status_dot(ok):
    c = "var(--accent)" if ok else "var(--danger)"
    return f'<span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:{c};box-shadow:0 0 8px {c};margin-right:8px"></span>'

def badge(text, color="var(--accent)"):
    return (f'<span style="background:{color}22;color:{color};border:1px solid {color}44;'
            f'border-radius:6px;padding:3px 10px;font-size:12px;font-family:var(--font-mono);font-weight:600">{text}</span>')

def prob_bar(label, prob, threshold=50.0, predicted=False):
    pct   = min(max(prob,0),100)
    color = "var(--accent)" if predicted else "rgba(55,85,140,.6)"
    glow  = "box-shadow:0 0 12px rgba(0,232,200,.4);" if predicted else ""
    tick  = " ✓" if predicted else ""
    st.markdown(f"""
    <div style="margin-bottom:12px">
        <div style="display:flex;justify-content:space-between;font-size:14px;
                    margin-bottom:6px;font-family:var(--font-mono)">
            <span style="color:var(--text)">{label}<span style="color:var(--accent);font-size:12px">{tick}</span></span>
            <span style="color:{'var(--accent)' if predicted else 'var(--muted)'};font-weight:600">{pct:.1f}%</span>
        </div>
        <div style="background:rgba(25,45,85,.5);border-radius:6px;height:7px;overflow:hidden">
            <div style="width:{pct}%;height:100%;background:{color};border-radius:6px;
                        transition:width .7s cubic-bezier(.22,1,.36,1);{glow}"></div>
        </div>
    </div>""", unsafe_allow_html=True)

def render_shard_map(shards, total=16):
    st.markdown('<p class="field-label">Ensemble Shard Status</p>', unsafe_allow_html=True)
    cols = st.columns(8)
    for i in range(total):
        active = i in shards
        with cols[i%8]:
            st.markdown(f"""
            <div style="background:{'linear-gradient(135deg,var(--accent),var(--accent2))' if active else 'rgba(18,30,60,.6)'};
                        height:34px;border-radius:8px;opacity:{'1' if active else '.38'};
                        {'box-shadow:0 0 16px rgba(0,232,200,.5)' if active else ''};
                        display:flex;align-items:center;justify-content:center;
                        font-family:var(--font-mono);font-size:9px;
                        color:#030810;font-weight:800;margin-bottom:4px">
                {'S'+str(i) if active else ''}
            </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

def lottie(src, height=180):
    components.html(f"""
    <script src="https://unpkg.com/@lottiefiles/lottie-player@2.0.8/dist/lottie-player.js"></script>
    <lottie-player src="{src}" background="transparent" speed="1"
        style="width:100%;height:{height}px;display:block;margin:0 auto"
        loop autoplay>
    </lottie-player>
    """, height=height, scrolling=False)


# ═══════════════════════════════════════════════════════════════════════════════
#  NAVBAR
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="sisa-nav">
    <div class="sisa-pulse"></div>
    <div class="sisa-nav-logo">⬡ SISA</div>
    <div class="sisa-nav-tag">Machine Unlearning Console</div>
</div>
""", unsafe_allow_html=True)

# ── Animated background particles (canvas) embedded once via components ───────
components.html("""
<style>
  #bg-canvas {
    position: fixed; top: 0; left: 0;
    width: 100vw; height: 100vh;
    pointer-events: none; z-index: 0;
    opacity: .45;
  }
</style>
<canvas id="bg-canvas"></canvas>
<script>
const canvas = document.getElementById('bg-canvas');
const ctx = canvas.getContext('2d');
canvas.width = window.innerWidth;
canvas.height = window.innerHeight;
window.addEventListener('resize', () => {
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;
});
const particles = Array.from({length: 55}, () => ({
  x: Math.random() * canvas.width,
  y: Math.random() * canvas.height,
  r: Math.random() * 1.6 + 0.4,
  dx: (Math.random() - 0.5) * 0.35,
  dy: (Math.random() - 0.5) * 0.35,
  opacity: Math.random() * 0.5 + 0.1,
  color: Math.random() > 0.5 ? '0,232,200' : '91,110,245'
}));
function drawParticles() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  particles.forEach(p => {
    p.x += p.dx; p.y += p.dy;
    if (p.x < 0) p.x = canvas.width;
    if (p.x > canvas.width) p.x = 0;
    if (p.y < 0) p.y = canvas.height;
    if (p.y > canvas.height) p.y = 0;
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
    ctx.fillStyle = `rgba(${p.color},${p.opacity})`;
    ctx.fill();
    particles.forEach(q => {
      const dist = Math.hypot(p.x - q.x, p.y - q.y);
      if (dist < 110) {
        ctx.beginPath();
        ctx.moveTo(p.x, p.y);
        ctx.lineTo(q.x, q.y);
        ctx.strokeStyle = `rgba(0,232,200,${0.06 * (1 - dist/110)})`;
        ctx.lineWidth = 0.6;
        ctx.stroke();
      }
    });
  });
  requestAnimationFrame(drawParticles);
}
drawParticles();
</script>
""", height=0, scrolling=False)


# ═══════════════════════════════════════════════════════════════════════════════
#  HERO
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center;padding:72px 0 56px">
    <div style="font-family:var(--font-mono);font-size:12px;letter-spacing:.22em;
                text-transform:uppercase;color:var(--accent);margin-bottom:20px;
                opacity:.8">
        Sharded · Isolated · Sliced · Aggregated
    </div>
    <h1 style="font-family:var(--font-head);font-size:64px;font-weight:800;
               letter-spacing:-0.05em;line-height:1.05;margin-bottom:18px;
               background:linear-gradient(120deg,var(--text) 0%,rgba(0,232,200,.9) 50%,var(--accent2) 100%);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text">
        Machine Unlearning<br>Console
    </h1>
    <p style="font-family:var(--font-body);font-size:19px;color:var(--muted);
              max-width:520px;margin:0 auto;line-height:1.65">
        Selectively erase data from a trained model — without full retraining.
        SISA retrains only the affected shard slices.
    </p>
    <div style="display:flex;justify-content:center;gap:14px;margin-top:36px;flex-wrap:wrap">
        <div style="background:rgba(0,232,200,.08);border:1px solid rgba(0,232,200,.22);
                    border-radius:10px;padding:12px 22px;font-family:var(--font-mono);
                    font-size:13px;color:var(--accent)">Classify X-Rays</div>
        <div style="background:rgba(255,61,107,.07);border:1px solid rgba(255,61,107,.22);
                    border-radius:10px;padding:12px 22px;font-family:var(--font-mono);
                    font-size:13px;color:var(--danger)">Selective Unlearn</div>
        <div style="background:rgba(91,110,245,.08);border:1px solid rgba(91,110,245,.22);
                    border-radius:10px;padding:12px 22px;font-family:var(--font-mono);
                    font-size:13px;color:var(--accent2)">Batch Accuracy</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — CLASSIFY
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-sep"></div>', unsafe_allow_html=True)
st.markdown("""
<div id="classify" class="section-title">
    <h2>X-Ray Classification</h2>
    <p>Upload a chest X-ray image — the SISA ensemble returns per-label confidence scores</p>
</div>
""", unsafe_allow_html=True)

# Upload area — centered, full-width
st.markdown('<span class="field-label">Upload Image</span>', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Drop a .png / .jpg chest X-ray",
    type=["png","jpg","jpeg"],
    label_visibility="collapsed",
    key="classify_upload",
)

if uploaded:
    pil = Image.open(uploaded)
    # Show image + meta in a centered card
    c1, c2, c3 = st.columns([1,2,1])
    with c2:
        st.image(pil, use_container_width=True)
        st.markdown(f"""
        <div style="font-family:var(--font-mono);font-size:13px;color:var(--muted);
                    text-align:center;margin-top:10px;line-height:1.8">
            <span style="color:var(--text)">{uploaded.name}</span> &nbsp;·&nbsp;
            {pil.size[0]}×{pil.size[1]} px &nbsp;·&nbsp; {uploaded.size/1024:.1f} KB
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1,2,1])
    with c2:
        run_clf = st.button("Run Classification", key="run_clf")
else:
    run_clf = False
    lottie("https://lottie.host/e23ef3c2-de12-45d3-8c21-1a7ab0b2ef80/YJT9Bs0WUH.json", height=160)
    st.markdown("""
    <div style="text-align:center;font-family:var(--font-body);font-size:16px;
                color:var(--muted);margin-bottom:8px">
        Upload an X-ray image above to get started
    </div>""", unsafe_allow_html=True)

if uploaded and run_clf:
    with st.spinner("Running inference on Modal GPU…"):
        uploaded.seek(0)
        result = call_backend(CLASSIFY_URL, {"image_b64": img_to_b64(uploaded), "filename": uploaded.name}, timeout=90)
    if result:
        st.session_state["last_classify"] = result

clf_result = st.session_state.get("last_classify")
if clf_result:
    if "error" in clf_result:
        st.error(clf_result["error"])
    else:
        top3      = clf_result.get("top3_predictions", [])
        all_conf  = clf_result.get("all_label_confidences", {})
        fname     = clf_result.get("filename", "")
        thresh_src = clf_result.get("thresholds_source","unknown")
        ckpt_src  = clf_result.get("checkpoint_source","")

        st.markdown(f"""
        <p style="font-family:var(--font-mono);font-size:12px;color:var(--muted);
                  text-align:center;margin-bottom:24px">
            Results · {fname} · thresholds: {thresh_src}{(' · ckpt: '+ckpt_src) if ckpt_src else ''}
        </p>""", unsafe_allow_html=True)

        # Top 3 cards — centered trio
        rank_labels = ["Top Prediction","Runner-up","Third"]
        rank_colors = ["var(--accent)","var(--accent2)","var(--muted)"]
        top_cols = st.columns(3)
        for i, pred in enumerate(top3[:3]):
            pf = pred.get("predicted", False)
            with top_cols[i]:
                st.markdown(f"""
                <div style="background:var(--surface2);
                            border:1px solid {'rgba(0,232,200,.4)' if pf else 'var(--border2)'};
                            border-radius:16px;padding:24px 18px;text-align:center;
                            backdrop-filter:blur(16px);
                            {'box-shadow:0 8px 40px rgba(0,232,200,.12)' if pf else ''};
                            animation:fadeUp .45s ease {i*.1:.2f}s both;
                            transition:transform .25s">
                    <div style="font-family:var(--font-mono);font-size:10px;
                                color:{rank_colors[i]};letter-spacing:.14em;
                                text-transform:uppercase;margin-bottom:10px;font-weight:600">
                        {rank_labels[i]}
                    </div>
                    <div style="font-family:var(--font-head);font-size:17px;
                                font-weight:700;color:var(--text);margin-bottom:12px;
                                line-height:1.3">{pred['label']}</div>
                    <div style="font-family:var(--font-head);font-size:40px;
                                font-weight:800;letter-spacing:-0.04em;
                                color:{'var(--accent)' if pf else 'var(--muted)'};
                                {'text-shadow:0 0 28px rgba(0,232,200,.55)' if pf else ''}">
                        {pred['confidence']:.1f}%
                    </div>
                    <div style="font-family:var(--font-mono);font-size:11px;
                                color:{'var(--accent)' if pf else 'var(--muted)'};
                                margin-top:8px;letter-spacing:.06em">
                        {'confirmed' if pf else 'sub-threshold'}
                    </div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<p class="field-label" style="text-align:center">All Labels — Confidence</p>',
                    unsafe_allow_html=True)

        sorted_labels = sorted(all_conf.items(), key=lambda x: _conf_pct(x[1]), reverse=True)
        c1, c2 = st.columns(2)
        half = len([l for l,v in sorted_labels if _conf_pct(v) >= 0.5])
        eligible = [(l,v) for l,v in sorted_labels if _conf_pct(v) >= 0.5]
        mid = (len(eligible)+1)//2
        with c1:
            for label, conf_val in eligible[:mid]:
                prob_bar(label, _conf_pct(conf_val), _thresh_pct(conf_val), _predicted(conf_val))
        with c2:
            for label, conf_val in eligible[mid:]:
                prob_bar(label, _conf_pct(conf_val), _thresh_pct(conf_val), _predicted(conf_val))


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — UNLEARN
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-sep"></div>', unsafe_allow_html=True)
st.markdown("""
<div id="unlearn" class="section-title">
    <h2>Selective Unlearning</h2>
    <p>Provide image IDs to erase — SISA retrains only the affected shard slices</p>
</div>
""", unsafe_allow_html=True)

# Info callout
st.markdown("""
<div style="background:rgba(255,61,107,.07);border:1px solid rgba(255,61,107,.25);
            border-radius:14px;padding:18px 24px;margin-bottom:28px;
            font-family:var(--font-body);font-size:15px;color:rgba(255,100,130,.9);line-height:1.7">
    <strong style="font-weight:700;font-size:16px">Irreversible operation.</strong>
    The affected shard slices will be fully retrained.
    Provide IDs exactly as they appear in
    <code style="font-family:var(--font-mono);background:rgba(255,61,107,.12);
                  padding:2px 8px;border-radius:5px;font-size:13px">mapper.json</code>.
</div>""", unsafe_allow_html=True)

# IDs input — full width
st.markdown('<span class="field-label">Image IDs to Forget</span>', unsafe_allow_html=True)
ids_input = st.text_area(
    "ids",
    placeholder="00000001_000.png\n00000002_001.png\n00000003_002.png",
    height=150,
    label_visibility="collapsed",
)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<span class="field-label">Upload Images (enables before/after confidence scoring)</span>',
            unsafe_allow_html=True)
st.markdown("""
<div style="background:var(--surface2);border:1px solid var(--border);
            border-radius:12px;padding:14px 18px;margin-bottom:12px;
            font-family:var(--font-body);font-size:15px;color:var(--muted);line-height:1.7">
    Upload the images you want to unlearn. The backend scores each image
    <strong style="color:var(--text)">before</strong> and
    <strong style="color:var(--text)">after</strong> retraining —
    the core proof of unlearning via the Forget Score.
</div>""", unsafe_allow_html=True)

uploaded_unlearn = st.file_uploader(
    "unlearn_imgs", type=["png","jpg","jpeg"],
    accept_multiple_files=True, label_visibility="collapsed", key="unlearn_imgs",
)
if uploaded_unlearn:
    st.markdown(f'<p style="font-family:var(--font-mono);font-size:13px;color:var(--muted);'
                f'margin:6px 0 16px">{len(uploaded_unlearn)} image(s) ready</p>',
                unsafe_allow_html=True)

with st.expander("How is unlearning measured?"):
    st.markdown("""
    <div style="font-family:var(--font-body);font-size:15px;color:var(--muted);
                line-height:1.8;padding:6px 0">
        <strong style="color:var(--text)">Overall accuracy won't change — that's by design.</strong><br><br>
        SISA retrains only the affected shard slices. Removing a handful of images barely moves global accuracy.
        <br><br>
        <strong style="color:var(--text)">What we measure: Forget Score.</strong><br><br>
        A model that trained on an image will be confident about it.
        After unlearning, confidence should drop on those specific images.<br><br>
        <strong style="color:var(--accent)">Forget Score = mean confidence drop across forgotten images (0–100 pp).</strong><br>
        A score above ~10 pp signals meaningful unlearning.
        Each round accumulates — repeated unlearn rounds increase the score.
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
c1, c2, c3 = st.columns([1,2,1])
with c2:
    run_unlearn = st.button("Execute Unlearn", key="run_unlearn")

if run_unlearn:
    raw_ids = [l.strip() for l in ids_input.splitlines() if l.strip()]
    if not raw_ids:
        st.warning("Enter at least one image ID.")
    else:
        image_b64_map = {}
        if uploaded_unlearn:
            for uf in uploaded_unlearn:
                uf.seek(0)
                image_b64_map[uf.name] = base64.b64encode(uf.read()).decode()

        with st.spinner(f"Unlearning {len(raw_ids)} image(s) — retraining shard slices (2–8 min)…"):
            payload = {"image_ids": raw_ids}
            if image_b64_map:
                payload["image_b64_map"] = image_b64_map
            result = call_backend(UNLEARN_URL, payload, timeout=600)

        if result:
            st.session_state["last_unlearn"] = result

unlearn_result = st.session_state.get("last_unlearn")
if unlearn_result:
    if "error" in unlearn_result:
        st.error(unlearn_result["error"])
    else:
        status          = unlearn_result.get("status","")
        removed         = unlearn_result.get("images_removed",[])
        images_requested= unlearn_result.get("images_requested", removed)
        not_found       = unlearn_result.get("not_found_ids",[])
        root_before     = unlearn_result.get("merkle_root_before","")
        root_after      = unlearn_result.get("merkle_root_after","")
        elapsed_s       = unlearn_result.get("unlearn_time_seconds",0)
        shards          = unlearn_result.get("shards_retrained",[])
        removed_details = unlearn_result.get("removed_image_details",{})
        clf_checkpoints = unlearn_result.get("clf_checkpoints_retrained",[])
        forget_score    = unlearn_result.get("forget_score", None)
        per_img_forget  = unlearn_result.get("per_image_forget_stats",[])
        pre_acc         = unlearn_result.get("pre_deletion_accuracy",{})
        post_acc        = unlearn_result.get("post_deletion_accuracy",{})
        pre_per_img     = unlearn_result.get("pre_deletion_per_image",[])
        post_per_img    = unlearn_result.get("post_deletion_per_image",[])

        # Derive forget score if missing
        if forget_score is None and pre_per_img and post_per_img:
            pre_by  = {e["image"]:e for e in pre_per_img  if "error" not in e}
            post_by = {e["image"]:e for e in post_per_img if "error" not in e}
            drops = []; df = []
            for n, pe in pre_by.items():
                if n in post_by:
                    b = pe.get("max_gt_label_confidence",0)
                    a = post_by[n].get("max_gt_label_confidence",0)
                    drops.append(b-a)
                    df.append({"image":n,"confidence_before":b,"confidence_after":a,
                               "confidence_drop":b-a,"unlearned":b-a>5})
            if drops:
                forget_score = round(sum(drops)/len(drops),2)
                per_img_forget = df

        ok = status == "ok"
        bc = "var(--accent)" if ok else "var(--warn)"
        st.markdown(f"""
        <div style="background:{bc}12;border:1px solid {bc}44;border-radius:12px;
                    padding:16px 22px;margin:20px 0;display:flex;align-items:center;gap:10px">
            {status_dot(ok)}
            <span style="font-family:var(--font-body);font-size:16px;color:{bc};font-weight:600">
                {'Unlearn complete' if ok else 'No-op — no IDs matched'}
            </span>
            <span style="margin-left:auto;font-family:var(--font-mono);font-size:13px;color:var(--muted)">
                {elapsed_s:.1f}s
            </span>
        </div>""", unsafe_allow_html=True)

        m1,m2,m3,m4 = st.columns(4)
        with m1: st.metric("Removed", len(removed))
        with m2: st.metric("Not Found", len(not_found))
        with m3: st.metric("Shards Retrained", len(shards))
        with m4:
            if forget_score is not None:
                st.metric("Forget Score", f"{forget_score:.1f} pp")
            else:
                st.metric("Forget Score", "N/A")

        if shards:
            st.markdown("<br>", unsafe_allow_html=True)
            render_shard_map(shards)

        if root_before or root_after:
            st.markdown(f"""
            <div style="background:var(--surface2);border:1px solid var(--border);
                        border-radius:12px;padding:18px 22px;margin-bottom:20px;
                        font-family:var(--font-mono);font-size:13px">
                <div style="color:var(--muted);font-size:10px;letter-spacing:.14em;
                            text-transform:uppercase;margin-bottom:12px">Merkle Root Chain</div>
                <div style="color:var(--warn);margin-bottom:8px;line-height:1.7">
                    <span style="color:var(--muted)">BEFORE &nbsp;</span>{root_before[:52]}…
                </div>
                <div style="color:var(--accent);line-height:1.7">
                    <span style="color:var(--muted)">AFTER  &nbsp;&nbsp;</span>{root_after[:52]}…
                </div>
            </div>""", unsafe_allow_html=True)

        if forget_score is not None and per_img_forget:
            n_unlearned = sum(1 for fe in per_img_forget if fe.get("unlearned"))
            fs_color = "var(--accent)" if forget_score>=15 else "var(--warn)" if forget_score>=5 else "var(--danger)"
            fs_label = "Strong signal" if forget_score>=15 else "Moderate signal" if forget_score>=5 else "Weak signal"

            st.markdown(f"""
            <div style="background:var(--surface);border:1px solid {fs_color}33;
                        border-radius:18px;padding:28px 32px;margin-bottom:24px;
                        backdrop-filter:blur(18px)">
                <div style="display:flex;align-items:flex-end;justify-content:space-between;
                            margin-bottom:18px">
                    <div>
                        <div style="font-family:var(--font-mono);font-size:11px;color:var(--muted);
                                    letter-spacing:.14em;text-transform:uppercase;margin-bottom:8px">
                            Forget Score
                        </div>
                        <div style="font-family:var(--font-head);font-size:56px;font-weight:800;
                                    letter-spacing:-0.05em;line-height:1;color:{fs_color};
                                    text-shadow:0 0 36px {fs_color}55">
                            {forget_score:.1f}
                            <span style="font-size:22px;font-weight:500;opacity:.7">pp</span>
                        </div>
                        <div style="font-family:var(--font-body);font-size:15px;
                                    color:{fs_color};margin-top:8px;font-weight:600">{fs_label}</div>
                    </div>
                    <div style="text-align:right;padding-bottom:10px">
                        <div style="font-family:var(--font-head);font-size:32px;
                                    font-weight:800;color:var(--text)">{n_unlearned}/{len(per_img_forget)}</div>
                        <div style="font-family:var(--font-mono);font-size:11px;color:var(--muted)">
                            images with &gt;5 pp drop
                        </div>
                    </div>
                </div>
                <div style="background:rgba(25,45,85,.5);border-radius:8px;height:10px;overflow:hidden">
                    <div style="width:{min(forget_score,100):.1f}%;height:100%;
                                background:linear-gradient(90deg,{fs_color}bb,{fs_color});
                                border-radius:8px;box-shadow:0 0 14px {fs_color}88;
                                transition:width .8s cubic-bezier(.22,1,.36,1)"></div>
                </div>
            </div>""", unsafe_allow_html=True)

            st.markdown('<p class="field-label">Per-Image — Before vs After Unlearning</p>',
                        unsafe_allow_html=True)
            for fe in per_img_forget:
                nm  = fe.get("image","?")
                bef = fe.get("confidence_before",0)
                aft = fe.get("confidence_after",0)
                drp = fe.get("confidence_drop",0)
                ul  = fe.get("unlearned",False)
                dc  = "var(--accent)" if ul else "var(--warn)"
                ac  = "var(--accent)" if aft < bef else "var(--danger)"
                st.markdown(f"""
                <div style="background:var(--surface);
                            border:1px solid {'rgba(0,232,200,.2)' if ul else 'var(--border)'};
                            border-radius:14px;padding:18px 22px;margin-bottom:12px;
                            backdrop-filter:blur(14px);
                            {'box-shadow:0 4px 24px rgba(0,232,200,.07)' if ul else ''}">
                    <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px">
                        <span style="color:{dc};font-weight:700;font-size:16px">
                            {'✓' if ul else '~'}
                        </span>
                        <span style="font-family:var(--font-mono);font-size:14px;
                                     color:var(--text);font-weight:600">{nm}</span>
                        <span style="margin-left:auto;font-family:var(--font-head);font-size:16px;
                                     color:{dc};font-weight:700">{drp:+.1f} pp</span>
                    </div>
                    <div style="margin-bottom:10px">
                        <div style="display:flex;justify-content:space-between;
                                    font-family:var(--font-mono);font-size:11px;
                                    color:var(--muted);margin-bottom:5px">
                            <span>BEFORE</span><span style="color:var(--warn);font-weight:600">{bef:.1f}%</span>
                        </div>
                        <div style="background:rgba(25,45,85,.5);border-radius:5px;height:6px;overflow:hidden">
                            <div style="width:{min(bef,100):.1f}%;height:100%;background:var(--warn);border-radius:5px"></div>
                        </div>
                    </div>
                    <div>
                        <div style="display:flex;justify-content:space-between;
                                    font-family:var(--font-mono);font-size:11px;
                                    color:var(--muted);margin-bottom:5px">
                            <span>AFTER</span><span style="color:{ac};font-weight:600">{aft:.1f}%</span>
                        </div>
                        <div style="background:rgba(25,45,85,.5);border-radius:5px;height:6px;overflow:hidden">
                            <div style="width:{min(aft,100):.1f}%;height:100%;background:{ac};border-radius:5px;
                                        box-shadow:0 0 8px {ac}55"></div>
                        </div>
                    </div>
                </div>""", unsafe_allow_html=True)

        if pre_acc or post_acc:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<p class="field-label">Accuracy on Forgotten Set: Before vs After</p>',
                        unsafe_allow_html=True)
            ca, cb = st.columns(2)
            for col, lbl, ab, bc_ in [(ca,"BEFORE",pre_acc,"var(--warn)"),(cb,"AFTER",post_acc,"var(--accent)")]:
                with col:
                    ap = ab.get("accuracy_pct",0)
                    ag = ab.get("avg_gt_confidence_pct",0)
                    nk = ab.get("correctly_predicted_count",0)
                    nt = ab.get("total_scored",0)
                    st.markdown(f"""
                    <div style="background:var(--surface2);border:1px solid {bc_}30;
                                border-radius:14px;padding:24px">
                        <div style="font-family:var(--font-mono);font-size:11px;color:var(--muted);
                                    letter-spacing:.14em;text-transform:uppercase;margin-bottom:10px">{lbl}</div>
                        <div style="font-family:var(--font-head);font-size:44px;font-weight:800;
                                    letter-spacing:-0.04em;color:{bc_};
                                    text-shadow:0 0 24px {bc_}44;margin-bottom:6px">{ap:.1f}%</div>
                        <div style="font-family:var(--font-mono);font-size:12px;color:var(--muted);
                                    margin-bottom:14px">{nk}/{nt} correct · avg conf {ag:.1f}%</div>
                        <div style="background:rgba(25,45,85,.5);border-radius:5px;height:6px;overflow:hidden">
                            <div style="width:{min(ap,100):.1f}%;height:100%;background:{bc_};border-radius:5px;
                                        box-shadow:0 0 10px {bc_}66"></div>
                        </div>
                    </div>""", unsafe_allow_html=True)

        if removed_details:
            with st.expander("Removed Image Details"):
                st.json(removed_details)
        with st.expander("Raw JSON Response"):
            st.code(json.dumps(unlearn_result, indent=2), language="json")


# ═══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — ACCURACY
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-sep"></div>', unsafe_allow_html=True)
st.markdown("""
<div id="accuracy" class="section-title">
    <h2>Batch Accuracy Evaluation</h2>
    <p>Upload multiple X-rays with ground-truth labels and measure ensemble accuracy</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<span class="field-label">Upload X-Ray Images</span>', unsafe_allow_html=True)
batch_files = st.file_uploader(
    "accuracy_imgs", type=["png","jpg","jpeg"],
    accept_multiple_files=True, label_visibility="collapsed", key="acc_imgs",
)

if batch_files:
    st.markdown(f'<p style="font-family:var(--font-mono);font-size:13px;color:var(--muted);'
                f'margin:8px 0 22px">{len(batch_files)} file(s) loaded</p>', unsafe_allow_html=True)

    st.markdown('<span class="field-label">Assign Ground-Truth Labels</span>', unsafe_allow_html=True)
    if "label_assignments" not in st.session_state:
        st.session_state["label_assignments"] = {}

    for uf in batch_files:
        chosen = st.multiselect(
            uf.name, LABELS,
            default=st.session_state["label_assignments"].get(uf.name, ["No Finding"]),
            key=f"labels_{uf.name}",
        )
        st.session_state["label_assignments"][uf.name] = chosen

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1,2,1])
    with c2:
        run_acc = st.button("Run Accuracy Eval", key="run_acc")

    if run_acc:
        items = []
        for uf in batch_files:
            uf.seek(0)
            items.append({
                "filename":    uf.name,
                "image_b64":   img_to_b64(uf),
                "true_labels": st.session_state["label_assignments"].get(uf.name,["No Finding"]),
            })
        with st.spinner("Evaluating batch on Modal GPU…"):
            result = call_backend(ACCURACY_URL, {"images": items}, timeout=300)
        if result:
            st.session_state["last_accuracy"] = result
else:
    lottie("https://lottie.host/75dc2b15-c5c9-4d94-b573-0e8b8f2fd61b/kFfxXvM5ah.json", height=150)
    st.markdown("""
    <div style="text-align:center;font-family:var(--font-body);font-size:16px;
                color:var(--muted);margin-bottom:8px">
        Upload X-ray images above to begin batch evaluation
    </div>""", unsafe_allow_html=True)

acc_result = st.session_state.get("last_accuracy")
if acc_result:
    if "error" in acc_result:
        st.error(acc_result["error"])
    else:
        summary = acc_result.get("summary",{})
        per_img = acc_result.get("per_image",[])
        total   = summary.get("total_images",0)
        correct = summary.get("correctly_predicted",0)
        acc     = summary.get("accuracy_pct",0)
        avg_c   = summary.get("avg_max_confidence_pct",0)

        st.markdown("<br>", unsafe_allow_html=True)
        m1,m2,m3,m4 = st.columns(4)
        with m1: st.metric("Total Images", total)
        with m2: st.metric("Correct", correct)
        with m3: st.metric("Accuracy", f"{acc:.1f}%")
        with m4: st.metric("Avg Confidence", f"{avg_c:.1f}%")

        st.markdown("<br>", unsafe_allow_html=True)
        bar_color = "var(--accent)" if acc>=70 else "var(--warn)" if acc>=40 else "var(--danger)"
        st.markdown(f"""
        <div style="background:var(--surface);border:1px solid {bar_color}33;
                    border-radius:18px;padding:24px 28px;margin-bottom:28px;backdrop-filter:blur(16px)">
            <div style="display:flex;justify-content:space-between;font-family:var(--font-mono);
                        font-size:11px;color:var(--muted);letter-spacing:.14em;
                        text-transform:uppercase;margin-bottom:10px">
                <span>Overall Accuracy</span>
                <span style="color:{bar_color};font-weight:700;font-size:18px;
                             text-shadow:0 0 16px {bar_color}66">{acc:.1f}%</span>
            </div>
            <div style="background:rgba(25,45,85,.5);border-radius:8px;height:10px;overflow:hidden">
                <div style="width:{min(acc,100):.1f}%;height:100%;
                            background:linear-gradient(90deg,{bar_color}aa,{bar_color});
                            border-radius:8px;box-shadow:0 0 16px {bar_color}77;
                            transition:width .8s cubic-bezier(.22,1,.36,1)"></div>
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown('<p class="field-label">Per-Image Results</p>', unsafe_allow_html=True)
        for entry in per_img:
            fname    = entry.get("image","?")
            gt       = entry.get("ground_truth",[])
            top3e    = entry.get("top3_predictions",[])
            max_conf = entry.get("max_gt_label_confidence",0)
            correct_e= entry.get("predicted_correctly",False)
            if "error" in entry:
                st.markdown(f'<div style="font-family:var(--font-mono);font-size:13px;'
                            f'color:var(--danger);padding:8px 0">{fname}: {entry["error"]}</div>',
                            unsafe_allow_html=True)
                continue
            rb  = "var(--surface2)" if correct_e else "rgba(255,61,107,.06)"
            rbo = "rgba(0,232,200,.2)" if correct_e else "rgba(255,61,107,.25)"
            ic  = "var(--accent)" if correct_e else "var(--danger)"
            t3  = "  ·  ".join(f"{p['label']} <strong style='color:var(--text)'>{p['confidence']:.0f}%</strong>"
                                for p in top3e)
            gt_str = ", ".join(gt) if isinstance(gt,list) else str(gt)
            st.markdown(f"""
            <div style="background:{rb};border:1px solid {rbo};border-radius:14px;
                        padding:16px 22px;margin-bottom:10px;backdrop-filter:blur(12px)">
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px">
                    <span style="color:{ic};font-weight:700;font-size:16px;
                                 {'text-shadow:0 0 10px rgba(0,232,200,.5)' if correct_e else ''}">
                        {'✓' if correct_e else '✗'}
                    </span>
                    <strong style="color:var(--text);font-size:14px;font-family:var(--font-mono)">{fname}</strong>
                    <span style="margin-left:auto;color:{ic};font-weight:700;font-size:14px">
                        {max_conf:.1f}% on GT
                    </span>
                </div>
                <div style="font-family:var(--font-mono);font-size:12px;color:var(--muted);
                            line-height:1.9;padding-left:4px">
                    GT: <span style="color:var(--text);font-weight:500">{gt_str}</span><br>
                    Top-3: {t3}
                </div>
            </div>""", unsafe_allow_html=True)

        with st.expander("Raw JSON Response"):
            st.code(json.dumps(acc_result, indent=2), language="json")

# Footer
st.markdown("""
<div style="text-align:center;padding:56px 0 24px;font-family:var(--font-mono);
            font-size:12px;color:var(--muted);letter-spacing:.08em">
    SISA — Sharded Isolated Sliced Aggregated &nbsp;·&nbsp; Machine Unlearning Console
</div>""", unsafe_allow_html=True)