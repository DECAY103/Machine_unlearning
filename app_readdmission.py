import streamlit as st
from modal_tabular_sisa import render_diagnose_tab, render_unlearn_tab

# ── Config ────────────────────────────────────────────────────────────────────
def load_secrets():
    try:
        return {
            "classify": st.secrets["CLASSIFY_URL"],
            "unlearn":  st.secrets["UNLEARN_URL"]
        }
    except (KeyError, FileNotFoundError):
        st.error("Configuration Error: Webhook URLs missing from secrets.")
        st.stop()

URLS = load_secrets()
CLASSIFY_URL = URLS["classify"]
UNLEARN_URL  = URLS["unlearn"]

st.set_page_config(
    page_title="SISA Console | Ethical AI",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">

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
    --font-body: 'Inter', sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
}

/* ── Reset ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--font-body) !important;
}

#MainMenu, footer, header, [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }

/* ── Animated background orbs ── */
[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed; inset: 0; z-index: 0;
    pointer-events: none;
    background:
        radial-gradient(ellipse 70% 55% at 12% 8%,  rgba(0,232,200,0.11) 0%, transparent 58%),
        radial-gradient(ellipse 60% 50% at 88% 92%,  rgba(91,110,245,0.12) 0%, transparent 58%),
        radial-gradient(ellipse 45% 35% at 50% 50%,  rgba(0,232,200,0.04) 0%, transparent 65%);
    animation: orbDrift 30s ease-in-out infinite alternate;
}
@keyframes orbDrift {
    0%   { transform: scale(1) translate(0%, 0%); }
    100% { transform: scale(1.05) translate(1%, -2%); }
}

/* ── Tabs Styling ── */
[data-baseweb="tab-list"] { gap: 16px; background: transparent; padding-bottom: 12px; border-bottom: 1px solid var(--border); }
[data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    border-bottom: 3px solid transparent !important;
    border-radius: 0 !important;
    padding: 12px 16px !important;
    color: var(--muted) !important;
    font-family: var(--font-body) !important;
    font-size: 14px !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    transition: all 0.2s ease;
}
[data-baseweb="tab"][aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 3px solid var(--accent) !important;
    background: linear-gradient(to top, rgba(0, 232, 200, 0.05), transparent) !important;
    text-shadow: 0 0 10px rgba(0,232,200,0.3);
}

/* ── Inputs & Buttons ── */
[data-testid="stTextInput"] input, [data-testid="stSelectbox"] select, [data-testid="stTextArea"] textarea {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
    border: 1px solid var(--border) !important;
}
[data-testid="stFormSubmitButton"] > button, [data-testid="stButton"] > button {
    background: linear-gradient(135deg, rgba(0,232,200,.12), rgba(91,110,245,.10)) !important;
    border: 1px solid rgba(0,232,200,.45) !important;
    color: var(--accent) !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 10px 24px !important;
    transition: all 0.2s ease !important;
}
[data-testid="stFormSubmitButton"] > button:hover, [data-testid="stButton"] > button:hover {
    box-shadow: 0 0 20px rgba(0,232,200,.20) !important;
    transform: translateY(-2px) !important;
    border-color: var(--accent) !important;
}

/* ── Cards & Containers ── */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}
.comparison-card {
    background: rgba(9,18,42,0.6);
    border: 1px solid rgba(0,232,200,0.2);
    padding: 24px;
    border-radius: 12px;
    text-align: center;
}
.field-label { 
    font-family: var(--font-body); 
    font-size: 12px; 
    font-weight: 700; 
    letter-spacing: 0.05em; 
    text-transform: uppercase; 
    color: var(--muted); 
    margin-bottom: 8px; 
    display: block; 
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="padding: 40px 0 20px; max-width: 800px;">
    <div style="display: inline-block; background: rgba(0,232,200,0.1); color: var(--accent); padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 700; letter-spacing: 1px; margin-bottom: 16px; border: 1px solid rgba(0,232,200,0.3);">
        SISA INFRASTRUCTURE PROTOCOL
    </div>
    <h1 style="font-size: 48px; font-weight: 800; color: var(--text); margin: 0 0 12px 0; line-height: 1.1;">
        Ethical AI <span style="color: var(--accent);">Console</span>
    </h1>
    <p style="font-size: 18px; color: var(--muted); line-height: 1.5; margin: 0;">
        Secure clinical intelligence with verifiable "Right to be Forgotten" proofs.
    </p>
</div>
<hr style="border: none; height: 1px; background: var(--border); margin: 0 0 24px 0;">
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Diagnostic Analysis", "Unlearning Protocol"])

with tab1:
    render_diagnose_tab(CLASSIFY_URL)

with tab2:
    render_unlearn_tab(CLASSIFY_URL, UNLEARN_URL)