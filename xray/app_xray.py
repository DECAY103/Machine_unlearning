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
            CLASSIFY_URL = "https://your-org--sisa-unlearn-classify.modal.run"
            UNLEARN_URL  = "https://your-org--sisa-unlearn-unlearn.modal.run"
            ACCURACY_URL = "https://your-org--sisa-unlearn-accuracy.modal.run"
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

# ── Global CSS (Terminal CLI Design System) ──────────────────────────────────
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">

<style>
:root {
    --bg:              #080808;
    --bg-deep:         #050505;
    --surface:         #0c0c0c;
    --border:          #1f521f;
    --border-bright:   #33ff00;
    --accent:          #33ff00;
    --accent-amber:    #ffb000;
    --error:           #ff3333;
    --text:            #33ff00;
    --muted:           #1f521f;
    --font-mono:       'JetBrains Mono', monospace;
    --text-glow:       0 0 5px rgba(51, 255, 0, 0.45);
}

/* ── Reset ─────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; margin: 0; }

html, body {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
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
    font-family: var(--font-mono) !important;
}

/* ── CRT Overlay / Scanlines ────────────────────────────────────────────────── */
[data-testid="stAppViewContainer"]::after {
    content: "";
    position: fixed; inset: 0; z-index: 99999;
    pointer-events: none;
    background: linear-gradient(rgba(18, 16, 16, 0) 50%, rgba(0, 0, 0, 0.2) 50%);
    background-size: 100% 4px;
    opacity: 0.65;
}

[data-testid="stAppViewContainer"] > * { position: relative; z-index: 1; }

/* ── Navbar ────────────────────────────────────── */
.sisa-nav {
    position: sticky; top: 0; z-index: 999;
    display: flex; align-items: center; gap: 16px;
    padding: 0 52px; height: 64px;
    background: var(--bg);
    border-bottom: 2px solid var(--border);
    margin: -1rem -1rem 0;
    width: calc(100% + 2rem);
}
.sisa-nav-logo {
    font-family: var(--font-mono);
    font-size: 20px; font-weight: 700;
    color: var(--text);
    text-shadow: var(--text-glow);
    white-space: nowrap;
}
.sisa-pulse {
    width: 8px; height: 8px; border-radius: 0%;
    background: var(--accent);
    box-shadow: 0 0 10px var(--accent);
    flex-shrink: 0;
}
.sisa-nav-tag {
    font-family: var(--font-mono);
    font-size: 10px; letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--text);
    opacity: 0.8;
    border-left: 1px solid var(--border);
    padding-left: 16px;
}

/* ── Main container ────────────────────────────── */
[data-testid="stMainBlockContainer"] {
    padding: 0 52px 80px !important;
    max-width: 1100px !important;
    margin: 0 auto !important;
}

/* ── Section divider (Technical Divider) ───────── */
.section-sep {
    height: 1px;
    border-top: 1px dashed var(--border);
    margin: 60px 0;
}

/* ── Centered section title ────────────────────── */
.section-title {
    text-align: left;
    margin-bottom: 48px;
    border-left: 3px solid var(--text);
    padding-left: 16px;
}
.section-title h2 {
    font-family: var(--font-mono);
    font-size: 26px; font-weight: 700;
    color: var(--text);
    text-transform: uppercase;
    margin-bottom: 8px;
    text-shadow: var(--text-glow);
}
.section-title p {
    font-family: var(--font-mono);
    font-size: 14px; color: var(--text);
    opacity: 0.75;
    line-height: 1.5;
}

/* ── Terminal Pane Card ─────────────────────────────────────────────────────── */
.glass {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 0px !important;
    padding: 24px;
    margin-bottom: 18px;
    box-shadow: none !important;
    animation: fadeUp .2s ease both;
}
.glass:hover {
    border-color: var(--border-bright) !important;
}
.glass-top-bar {
    height: 22px;
    background: var(--border);
    margin: -24px -24px 18px;
    border-radius: 0px;
    display: flex;
    align-items: center;
    padding: 0 10px;
    font-family: var(--font-mono);
    font-size: 10px;
    color: var(--bg);
    font-weight: 700;
    letter-spacing: 0.1em;
}
.glass:hover .glass-top-bar {
    background: var(--border-bright);
}
@keyframes fadeUp {
    from { opacity:0; transform:translateY(8px); }
    to   { opacity:1; transform:translateY(0); }
}

/* ── Inputs (Outline CLI style) ────────────────────────────────────────────── */
[data-testid="stTextInput"]  > div > div > input,
[data-testid="stTextArea"]   > div > div > textarea {
    background: var(--bg-deep) !important;
    border: 1px solid var(--border) !important;
    border-radius: 0px !important;
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
    font-size: 14px !important;
    padding: 10px 14px !important;
    text-shadow: var(--text-glow) !important;
}
[data-testid="stTextInput"]  > div > div > input:focus,
[data-testid="stTextArea"]   > div > div > textarea:focus {
    border-color: var(--border-bright) !important;
    outline: none !important;
}
[data-testid="stTextInput"] > label,
[data-testid="stTextArea"]  > label {
    font-family: var(--font-mono) !important;
    font-size: 11px !important; font-weight: 600 !important;
    color: var(--text) !important;
    opacity: 0.7 !important;
    letter-spacing: .12em !important;
    text-transform: uppercase !important;
}

/* ── File uploader ─────────────────────────────── */
[data-testid="stFileUploader"] {
    background: var(--surface) !important;
    border: 1px dashed var(--border) !important;
    border-radius: 0px !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: transparent !important;
    padding: 24px !important;
}

/* ── Buttons (Terminal Brackets style) ──────────── */
[data-testid="stButton"] > button {
    background: var(--bg) !important;
    border: 1px solid var(--text) !important;
    color: var(--text) !important;
    border-radius: 0px !important;
    font-family: var(--font-mono) !important;
    font-weight: 700 !important; font-size: 14px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
    padding: 10px 24px !important;
    width: 100% !important;
    box-shadow: none !important;
    text-shadow: var(--text-glow) !important;
    transition: all 50ms ease !important;
}
[data-testid="stButton"] > button:hover {
    background: var(--text) !important;
    color: var(--bg) !important;
    text-shadow: none !important;
}
[data-testid="stButton"] > button:active {
    background: var(--bg-deep) !important;
    color: var(--text) !important;
}

/* ── Select / multiselect ──────────────────────── */
[data-testid="stSelectbox"]    > div > div,
[data-testid="stMultiSelect"]  > div > div {
    background: var(--bg-deep) !important;
    border: 1px solid var(--border) !important;
    border-radius: 0px !important;
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
}
[data-testid="stMultiSelect"] span[data-baseweb="tag"] {
    background: var(--border) !important;
    border: 1px solid var(--text) !important;
    color: var(--text) !important;
    font-family: var(--font-mono) !important;
    border-radius: 0px !important;
}

/* ── Metrics ───────────────────────────────────── */
[data-testid="stMetric"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 0px !important;
    padding: 18px 22px !important;
}
[data-testid="stMetric"]:hover {
    border-color: var(--border-bright) !important;
}
[data-testid="stMetricLabel"] {
    color: var(--muted) !important; font-size:11px !important;
    font-family: var(--font-mono) !important;
    letter-spacing:.1em !important; text-transform:uppercase !important;
}
[data-testid="stMetricValue"] {
    color: var(--text) !important; font-size:32px !important;
    font-weight:700 !important; font-family:var(--font-mono) !important;
    text-shadow: var(--text-glow) !important;
}

/* ── Expander ──────────────────────────────────── */
[data-testid="stExpander"] {
    border: 1px solid var(--border) !important;
    border-radius: 0px !important;
    background: var(--bg) !important;
}

/* ── Image ─────────────────────────────────────── */
[data-testid="stImage"] img { border-radius: 0px; border: 1px solid var(--border); }

/* ── Scrollbar ─────────────────────────────────── */
::-webkit-scrollbar { width:5px; height:5px; }
::-webkit-scrollbar-track { background:transparent; }
::-webkit-scrollbar-thumb { background:var(--border); border-radius:0px; }

/* ── Code ──────────────────────────────────────── */
code, pre { font-family:var(--font-mono) !important; font-size:13px !important; color:var(--text) !important; }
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
    c = "var(--accent)" if ok else "var(--error)"
    return f'<span style="display:inline-block;width:8px;height:8px;background:{c};margin-right:8px"></span>'

def badge(text, color="var(--accent)"):
    return (f'<span style="background:transparent;color:{color};border:1px solid {color};'
            f'border-radius:0px;padding:3px 10px;font-size:12px;font-family:var(--font-mono);font-weight:600">{text}</span>')

def ascii_bar(prob):
    pct = min(max(prob, 0), 100)
    filled = int(round(pct / 4)) # 25 chars total
    bar = "█" * filled + "░" * (25 - filled)
    return f"[{bar}] {pct:.1f}%"

def prob_bar(label, prob, threshold=50.0, predicted=False):
    pct   = min(max(prob,0),100)
    filled = int(round(pct / 5)) # 20 chars total
    bar = "█" * filled + "░" * (20 - filled)
    color = "var(--accent)" if predicted else "var(--muted)"
    tick = " [OK]" if predicted else " [SUB]"
    st.markdown(f"""
    <div style="margin-bottom:12px; font-family:var(--font-mono); color:{color}">
        <div style="display:flex; justify-content:space-between; font-size:14px; margin-bottom:4px">
            <span>{label}{tick}</span>
            <span style="font-weight:700">{pct:.1f}%</span>
        </div>
        <div style="font-size:15px; letter-spacing:0.1em">[{bar}]</div>
    </div>""", unsafe_allow_html=True)

def render_shard_map(shards, total=16):
    st.markdown('<p class="field-label">&gt; SISA SHARDS RETRAIN STATUS</p>', unsafe_allow_html=True)
    cols = st.columns(8)
    for i in range(total):
        active = i in shards
        with cols[i%8]:
            st.markdown(f"""
            <div style="background:{'var(--accent)' if active else 'transparent'};
                        border: 1px solid var(--border);
                        height:34px;border-radius:0px;
                        display:flex;align-items:center;justify-content:center;
                        font-family:var(--font-mono);font-size:11px;
                        color:{'var(--bg)' if active else 'var(--muted)'};font-weight:700;margin-bottom:4px">
                {'S'+str(i) if active else '[ ]'}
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

# Static Line Canvas
components.html("""
<style>
  #bg-canvas {
    position: fixed; top: 0; left: 0;
    width: 100vw; height: 100vh;
    pointer-events: none; z-index: 0;
  }
</style>
<canvas id="bg-canvas"></canvas>
""", height=0, scrolling=False)


# ═══════════════════════════════════════════════════════════════════════════════
#  HERO
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown(r"""
<div style="text-align:left;padding:48px 0 36px;font-family:var(--font-mono)">
    <pre style="color:var(--accent);font-size:15px;line-height:1.2;background:transparent;border:none;margin-bottom:24px;text-shadow:var(--text-glow)">
 ____ ___ ____    _    
/ ___|_ _/ ___|  / \   
\___ \| |\___ \ / _ \  
 ___) | | ___) / ___ \ 
|____/___|____/_/   \_\
    </pre>
    <div style="color:var(--accent-amber);font-size:13px;margin-bottom:18px;font-weight:700">
        [ SYSTEM RUNNING ] &nbsp;·&nbsp; VOLUMES MOUNTED: SISA_RETRAIN_VOL
    </div>
    <h1 style="font-family:var(--font-mono);font-size:32px;font-weight:700;
               letter-spacing:-0.02em;line-height:1.2;margin-bottom:18px;
               color:var(--text);text-transform:uppercase;text-shadow:var(--text-glow)">
        &gt;_ machine_unlearning_console
    </h1>
    <p style="font-family:var(--font-mono);font-size:14px;color:var(--text);
              max-width:680px;line-height:1.65;opacity:0.8">
        selectively erase datasets from trained neural networks using isolated shard slice retraining loops. 
        ensures strict cryptographic forget compliance via merkle root tree validation.
    </p>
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

st.markdown('<span class="field-label">Upload Image</span>', unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Drop a .png / .jpg chest X-ray",
    type=["png","jpg","jpeg"],
    label_visibility="collapsed",
    key="classify_upload",
)

if uploaded:
    pil = Image.open(uploaded)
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
    <div style="text-align:center;font-family:var(--font-mono);font-size:14px;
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

        rank_labels = ["Top Prediction","Runner-up","Third"]
        top_cols = st.columns(3)
        for i, pred in enumerate(top3[:3]):
            pf = pred.get("predicted", False)
            with top_cols[i]:
                st.markdown(f"""
                <div style="background:var(--surface);
                            border:1px solid {'var(--accent)' if pf else 'var(--border)'};
                            border-radius:0px;padding:20px 16px;text-align:center;
                            color:var(--text)">
                    <div style="font-family:var(--font-mono);font-size:10px;
                                color:{'var(--accent)' if pf else 'var(--muted)'};letter-spacing:.14em;
                                text-transform:uppercase;margin-bottom:10px;font-weight:700">
                        // {rank_labels[i]}
                    </div>
                    <div style="font-family:var(--font-mono);font-size:16px;
                                font-weight:700;color:var(--text);margin-bottom:12px;
                                line-height:1.3;text-transform:uppercase">{pred['label']}</div>
                    <div style="font-family:var(--font-mono);font-size:36px;
                                font-weight:700;letter-spacing:-0.04em;
                                color:{'var(--accent)' if pf else 'var(--accent-amber)'};
                                text-shadow:var(--text-glow)">
                        {pred['confidence']:.1f}%
                    </div>
                    <div style="font-family:var(--font-mono);font-size:11px;
                                color:{'var(--accent)' if pf else 'var(--muted)'};
                                margin-top:8px;letter-spacing:.06em">
                        {'[ ACTIVE ]' if pf else '[ SUB ]'}
                    </div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<p class="field-label" style="text-align:center">All Labels — Confidence</p>',
                    unsafe_allow_html=True)

        sorted_labels = sorted(all_conf.items(), key=lambda x: _conf_pct(x[1]), reverse=True)
        c1, c2 = st.columns(2)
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

st.markdown("""
<div style="background:var(--surface);border:1px solid var(--accent-amber);
            border-radius:0px;padding:18px 24px;margin-bottom:28px;
            font-family:var(--font-mono);font-size:14px;color:var(--accent-amber);line-height:1.7">
    [ WARNING: DATA DELETION REQUEST RECEIVED ]<br>
    this operation is irreversible. the sisa ensemble will trigger parallel retraining of affected shard slices.
    input format: one image filename per line (must match mapper.json).
</div>""", unsafe_allow_html=True)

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
<div style="background:var(--surface);border:1px solid var(--border);
            border-radius:0px;padding:14px 18px;margin-bottom:12px;
            font-family:var(--font-mono);font-size:14px;color:var(--text);opacity:0.8;line-height:1.7">
    Upload the target images to evaluate SISA performance. The backend will score each image
    <strong>before</strong> and
    <strong>after</strong> unlearning to prove forget compliance.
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
    <div style="font-family:var(--font-mono);font-size:14px;color:var(--text);
                line-height:1.8;padding:6px 0">
        <strong>Overall accuracy won't change — that's by design.</strong><br><br>
        SISA retrains only the affected shard slices. Removing a handful of images barely moves global accuracy.
        <br><br>
        <strong>What we measure: Forget Score.</strong><br><br>
        A model that trained on an image will be confident about it.
        After unlearning, confidence should drop on those specific images.<br><br>
        <strong>Forget Score = mean confidence drop across forgotten images (0–100 pp).</strong><br>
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
        st.markdown(f"""
        <div style="background:var(--surface);border:1px solid var(--accent);border-radius:0px;
                    padding:16px 22px;margin:20px 0;display:flex;align-items:center;gap:10px;color:var(--text)">
            {status_dot(ok)}
            <span style="font-family:var(--font-mono);font-size:14px;color:var(--text);font-weight:700">
                {'[SUCCESS] UNLEARNING PIPELINE EXECUTED' if ok else '[NO-OP] NO DATA MATCHED IN VOLUMES'}
            </span>
            <span style="margin-left:auto;font-family:var(--font-mono);font-size:13px;color:var(--text)">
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
            <div style="background:var(--surface);border:1px solid var(--border);
                        border-radius:0px;padding:18px 22px;margin-bottom:20px;
                        font-family:var(--font-mono);font-size:13px;color:var(--text)">
                <div style="color:var(--muted);font-size:10px;letter-spacing:.14em;
                            text-transform:uppercase;margin-bottom:12px">// MERKLE ROOT CHAIN</div>
                <div style="color:var(--text);margin-bottom:8px;line-height:1.7">
                    <span style="color:var(--muted)">BEFORE:</span> {root_before}
                </div>
                <div style="color:var(--accent-amber);line-height:1.7">
                    <span style="color:var(--muted)">AFTER: </span> {root_after}
                </div>
            </div>""", unsafe_allow_html=True)

        if forget_score is not None and per_img_forget:
            n_unlearned = sum(1 for fe in per_img_forget if fe.get("unlearned"))
            fs_label = "Strong unlearning signals detected" if forget_score>=15 else "Moderate unlearning signals detected" if forget_score>=5 else "Weak unlearning signals detected"

            st.markdown(f"""
            <div style="background:var(--surface);border:1px solid var(--accent);
                        border-radius:0px;padding:28px 32px;margin-bottom:24px;
                        color:var(--text)">
                <div style="display:flex;align-items:flex-end;justify-content:space-between;
                            margin-bottom:18px">
                    <div>
                        <div style="font-family:var(--font-mono);font-size:11px;color:var(--muted);
                                    letter-spacing:.14em;text-transform:uppercase;margin-bottom:8px">
                            // METRIC: FORGET PERSISTENCE SCORE
                        </div>
                        <div style="font-family:var(--font-mono);font-size:48px;font-weight:700;
                                    line-height:1;color:var(--accent);text-shadow:var(--text-glow)">
                            {forget_score:.1f} pp
                        </div>
                        <div style="font-family:var(--font-mono);font-size:13px;
                                    color:var(--accent-amber);margin-top:8px;font-weight:700">[ {fs_label.upper()} ]</div>
                    </div>
                    <div style="text-align:right;padding-bottom:10px">
                        <div style="font-family:var(--font-mono);font-size:28px;
                                    font-weight:700;color:var(--text)">{n_unlearned}/{len(per_img_forget)}</div>
                        <div style="font-family:var(--font-mono);font-size:11px;color:var(--muted)">
                            FILES DEVIATED &gt;5 pp
                        </div>
                    </div>
                </div>
                <div style="font-size:16px; letter-spacing:0.1em">
                    {ascii_bar(forget_score)}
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
                st.markdown(f"""
                <div style="background:var(--surface);
                            border:1px solid var(--border);
                            border-radius:0px;padding:18px 22px;margin-bottom:12px;
                            color:var(--text)">
                    <div style="display:flex;align-items:center;gap:10px;margin-bottom:14px">
                        <span style="color:var(--accent);font-weight:700;font-size:16px">
                            {'[OK]' if ul else '[~]'}
                        </span>
                        <span style="font-family:var(--font-mono);font-size:14px;
                                     color:var(--text);font-weight:700">{nm}</span>
                        <span style="margin-left:auto;font-family:var(--font-mono);font-size:16px;
                                     color:var(--accent-amber);font-weight:700">{drp:+.1f} pp</span>
                    </div>
                    <div style="margin-bottom:10px">
                        <div style="display:flex;justify-content:space-between;
                                    font-family:var(--font-mono);font-size:11px;
                                    color:var(--muted);margin-bottom:5px">
                            <span>BEFORE:</span><span>{ascii_bar(bef)}</span>
                        </div>
                    </div>
                    <div>
                        <div style="display:flex;justify-content:space-between;
                                    font-family:var(--font-mono);font-size:11px;
                                    color:var(--muted);margin-bottom:5px">
                            <span>AFTER: </span><span>{ascii_bar(aft)}</span>
                        </div>
                    </div>
                </div>""", unsafe_allow_html=True)

        if pre_acc or post_acc:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<p class="field-label">Accuracy on Forgotten Set: Before vs After</p>',
                        unsafe_allow_html=True)
            ca, cb = st.columns(2)
            for col, lbl, ab, bc_ in [(ca,"BEFORE",pre_acc,"var(--muted)"),(cb,"AFTER",post_acc,"var(--accent)")]:
                with col:
                    ap = ab.get("accuracy_pct",0)
                    ag = ab.get("avg_gt_confidence_pct",0)
                    nk = ab.get("correctly_predicted_count",0)
                    nt = ab.get("total_scored",0)
                    st.markdown(f"""
                    <div style="background:var(--surface);border:1px solid var(--border);
                                border-radius:0px;padding:24px">
                        <div style="font-family:var(--font-mono);font-size:11px;color:var(--muted);
                                    letter-spacing:.14em;text-transform:uppercase;margin-bottom:10px">// {lbl} ACCURACY</div>
                        <div style="font-family:var(--font-mono);font-size:36px;font-weight:700;
                                    color:var(--text);text-shadow:var(--text-glow);margin-bottom:6px">{ap:.1f}%</div>
                        <div style="font-family:var(--font-mono);font-size:12px;color:var(--muted);
                                    margin-bottom:14px">{nk}/{nt} PASS · AVG CONF {ag:.1f}%</div>
                        <div style="font-size:14px; letter-spacing:0.05em">{ascii_bar(ap)}</div>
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
    <div style="text-align:center;font-family:var(--font-mono);font-size:14px;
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
        st.markdown(f"""
        <div style="background:var(--surface);border:1px solid var(--border);
                    border-radius:0px;padding:24px 28px;margin-bottom:28px">
            <div style="display:flex;justify-content:space-between;font-family:var(--font-mono);
                        font-size:11px;color:var(--muted);letter-spacing:.14em;
                        text-transform:uppercase;margin-bottom:10px">
                <span>Overall Accuracy</span>
                <span style="color:var(--text);font-weight:700;font-size:18px">{acc:.1f}%</span>
            </div>
            <div style="font-size:16px; letter-spacing:0.1em">
                {ascii_bar(acc)}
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
                            f'color:var(--text);padding:8px 0">{fname}: {entry["error"]}</div>',
                            unsafe_allow_html=True)
                continue
            rb  = "var(--surface)" if correct_e else "var(--bg-deep)"
            t3  = "  ·  ".join(f"{p['label']} <strong style='color:var(--text)'>{p['confidence']:.0f}%</strong>"
                                for p in top3e)
            gt_str = ", ".join(gt) if isinstance(gt,list) else str(gt)
            st.markdown(f"""
            <div style="background:{rb};border:1px solid var(--border);border-radius:0px;
                        padding:16px 22px;margin-bottom:10px">
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px">
                    <span style="color:var(--accent);font-weight:700;font-size:16px">
                        {'[OK]' if correct_e else '[ERR]'}
                    </span>
                    <strong style="color:var(--text);font-size:14px;font-family:var(--font-mono)">{fname}</strong>
                    <span style="margin-left:auto;color:var(--text);font-weight:700;font-size:14px">
                        {max_conf:.1f}% GT CONF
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