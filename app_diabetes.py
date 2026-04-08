import streamlit as st
import pandas as pd
import numpy as np
import base64
import requests
import time
import hashlib
import io

CLASSIFY_URL = st.secrets.get("CLASSIFY_URL", "https://shezwandosa67--sisa-classify.modal.run")
UNLEARN_URL  = st.secrets.get("UNLEARN_URL",  "https://shezwandosa67--sisa-unlearn.modal.run")
STATUS_URL   = st.secrets.get("STATUS_URL",   "https://shezwandosa67--sisa-status.modal.run")
TRAIN_URL    = st.secrets.get("TRAIN_URL",    "https://shezwandosa67--sisa-train.modal.run")
VERIFY_URL   = st.secrets.get("VERIFY_URL",   "https://shezwandosa67--sisa-verify.modal.run")

st.set_page_config(
    page_title="SISA-BERT | Diabetic Readmission",
    page_icon="+ ",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  :root {
    --accent:  #00e8c8;
    --danger:  #ff3d6b;
    --warn:    #ffb300;
    --bg:      #0a1628;
    --surface: #111f3c;
    --border:  rgba(0,232,200,0.18);
    --text:    #e8f0fe;
    --muted:   #6b8cba;
    --font:    'Inter', sans-serif;
  }

  html, body, [class*="css"] { font-family: var(--font); }

  [data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b35 0%, #091222 100%);
    border-right: 1px solid var(--border);
  }

  .sisa-card {
    background: rgba(17,31,60,0.8);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
    backdrop-filter: blur(8px);
  }

  .metric-pill {
    display: inline-block;
    background: rgba(0,232,200,0.12);
    border: 1px solid var(--accent);
    color: var(--accent);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 13px;
    font-weight: 600;
    margin: 4px 2px;
  }

  .field-label {
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
    font-weight: 600;
    margin-bottom: 6px;
  }

  .hash-code {
    font-family: 'Courier New', monospace;
    font-size: 12px;
    color: var(--accent);
    word-break: break-all;
    background: rgba(0,0,0,0.3);
    padding: 8px 12px;
    border-radius: 6px;
    border: 1px solid var(--border);
  }

  .cmp-card {
    background: rgba(17,31,60,0.7);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px;
    text-align: center;
  }

  .big-num {
    font-size: 42px;
    font-weight: 800;
    letter-spacing: -2px;
    line-height: 1;
    margin: 8px 0;
  }

  .winner-badge {
    display: inline-block;
    background: linear-gradient(135deg, rgba(0,232,200,0.2), rgba(0,232,200,0.05));
    border: 1px solid var(--accent);
    border-radius: 8px;
    padding: 6px 18px;
    font-size: 18px;
    font-weight: 700;
    color: var(--accent);
    text-shadow: 0 0 12px rgba(0,232,200,0.5);
    margin: 4px 0 16px;
  }

  .shard-ok   { color: var(--accent); font-weight: 700; }
  .shard-miss { color: var(--danger); font-weight: 700; }

  hr { border-color: var(--border) !important; }
</style>
""", unsafe_allow_html=True)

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
        st.error("Request timed out. Modal cold-start can take approximately 30s. Please retry.")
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
    color  = "var(--accent)" if is_winner else "rgba(58,85,112,0.5)"
    glow   = "box-shadow:0 0 14px rgba(0,232,200,0.35);" if is_winner else ""
    tcol   = "var(--text)"   if is_winner else "var(--muted)"
    weight = "700"           if is_winner else "500"
    st.markdown(f"""
    <div style="margin-bottom:18px;">
      <div style="display:flex;justify-content:space-between;font-size:14px;font-weight:{weight};margin-bottom:6px;">
        <span style="color:{tcol}">{label}</span>
        <span style="color:{tcol}">{pct:.1f}%</span>
      </div>
      <div style="background:rgba(18,30,60,0.6);border-radius:8px;height:9px;overflow:hidden;">
        <div style="width:{pct}%;height:100%;background:{color};{glow}border-radius:8px;
                    transition:width 1.2s cubic-bezier(0.22,1,0.36,1);"></div>
      </div>
    </div>""", unsafe_allow_html=True)

LABEL_MAP = {
    "NO":   ("No Readmission",         "var(--accent)"),
    ">30":  ("Readmission > 30 Days",  "var(--warn)"),
    "<30":  ("Readmission < 30 Days",  "var(--danger)"),
}

with st.sidebar:
    st.markdown("## SISA-BERT")
    st.caption("Diabetic Readmission Predictor\nwith Machine Unlearning")
    st.divider()

    page = st.radio(
        "Navigation",
        ["Classify", "Unlearn", "System Status"],
        label_visibility="collapsed",
    )
    st.divider()

    st.markdown("<div class='field-label'>Architecture</div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-size:13px; color:var(--muted); line-height:1.8;'>
    • <b style='color:var(--text)'>Model</b>: DistilBERT<br>
    • <b style='color:var(--text)'>Shards</b>: 5 &nbsp;|&nbsp; <b style='color:var(--text)'>Slices</b>: 4<br>
    • <b style='color:var(--text)'>Classes</b>: NO / &gt;30 / &lt;30<br>
    • <b style='color:var(--text)'>Unlearn</b>: SISA retrain<br>
    • <b style='color:var(--text)'>Proof</b>: Merkle root
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("<div class='field-label'>Initial Setup</div>", unsafe_allow_html=True)
    st.caption("Run once to train all shards on Modal:")
    if st.button("Train All Shards", use_container_width=True):
        with st.spinner("Dispatching training job to Modal..."):
            res = call_post(TRAIN_URL, {}, timeout=3600)
            if res and res.get("status") == "ok":
                st.success(f"Training complete!\nMerkle root: {res['merkle_root'][:20]}...")
            else:
                st.error("Training failed or timed out.")

if page == "Classify":
    st.markdown("## Patient Classification")
    st.caption("Enter patient encounter parameters to get an ensemble readmission prediction from the SISA-BERT model.")

    with st.container(border=True):
        st.markdown("#### Patient Encounter Data")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("<div class='field-label'>Demographics</div>", unsafe_allow_html=True)
            age    = st.selectbox("Age Group", ["[40-50)", "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[0-10)", "[10-20)", "[20-30)", "[30-40)"])
            gender = st.selectbox("Gender", ["Female", "Male"])
            race   = st.selectbox("Race / Ethnicity", ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other"])

        with col2:
            st.markdown("<div class='field-label'>Admission Details</div>", unsafe_allow_html=True)
            time_in_hospital   = st.slider("Days in Hospital", 1, 14, 4)
            admission_type     = st.selectbox("Admission Type ID", [1, 2, 3, 4, 5, 6])
            discharge_disp     = st.selectbox("Discharge Disposition ID", [1, 2, 3, 4, 5, 6, 11, 18, 25])
            admission_source   = st.selectbox("Admission Source ID", [1, 2, 4, 7, 8, 9])

        with col3:
            st.markdown("<div class='field-label'>Clinical Measures</div>", unsafe_allow_html=True)
            num_lab      = st.number_input("Lab Procedures",  1, 132, 44)
            num_procs    = st.number_input("Procedures",      0, 6,   1)
            num_meds     = st.number_input("Medications",     1, 81,  15)
            num_diag     = st.number_input("No. Diagnoses",   1, 16,  8)
            a1c          = st.selectbox("A1C Result",         ["None", "Norm", ">7", ">8"])
            max_glu      = st.selectbox("Max Glu Serum",      ["None", "Norm", ">200", ">300"])
            insulin      = st.selectbox("Insulin",            ["No", "Steady", "Up", "Down"])
            diabetes_med = st.selectbox("Diabetes Med",       ["Yes", "No"])
            change       = st.selectbox("Med Change",         ["No", "Ch"])

        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("Run Ensemble Classification", type="primary", use_container_width=True)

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

        csv_b64 = df_to_b64(payload_df)

        st.markdown("---")
        with st.spinner("Querying SISA ensemble..."):
            res = call_post(CLASSIFY_URL, {"csv_b64": csv_b64})

        if res and res.get("status") == "ok":
            probs  = res["predictions"][0]["probabilities"]
            winner = max(probs, key=probs.get)
            label, color = LABEL_MAP[winner]

            st.markdown("#### Prediction Result")
            st.markdown(f"""
            <div class='sisa-card' style='text-align:center; padding:28px;'>
              <div class='field-label'>Ensemble Prediction</div>
              <div class='winner-badge'>{label}</div>
              <div style='color:var(--muted); font-size:13px;'>
                Aggregated from 5 SISA shards via soft-voting
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### Probability Distribution")
            prob_bar("No Readmission",          probs["NO"],   is_winner=(winner == "NO"))
            prob_bar("Readmission > 30 Days",   probs[">30"],  is_winner=(winner == ">30"))
            prob_bar("Readmission < 30 Days",   probs["<30"],  is_winner=(winner == "<30"))

            with st.expander("Raw API response"):
                st.json(res)

    st.markdown("---")
    st.markdown("#### Or: Classify a Known Encounter ID")
    st.caption("Looks up a row from the local diabetic_data.csv and classifies it.")

    local_df = load_local_dataset()
    if local_df is not None:
        eid_input = st.text_input("Encounter ID", placeholder="e.g. 2278392")
        if st.button("Classify by ID") and eid_input:
            try:
                eid = int(eid_input.strip())
                row_df = local_df[local_df["encounter_id"] == eid]
                if row_df.empty:
                    st.warning("Encounter ID not found in local dataset.")
                else:
                    csv_b64 = df_to_b64(row_df.head(1))
                    with st.spinner("Classifying..."):
                        res = call_post(CLASSIFY_URL, {"csv_b64": csv_b64})
                    if res and res.get("status") == "ok":
                        probs  = res["predictions"][0]["probabilities"]
                        winner = max(probs, key=probs.get)
                        label, color = LABEL_MAP[winner]
                        st.success(f"Prediction: {label}")
                        prob_bar("No Readmission",         probs["NO"],  is_winner=(winner == "NO"))
                        prob_bar("Readmission > 30 Days",  probs[">30"], is_winner=(winner == ">30"))
                        prob_bar("Readmission < 30 Days",  probs["<30"], is_winner=(winner == "<30"))
            except ValueError:
                st.error("Please enter a valid integer Encounter ID.")
    else:
        st.info("Place diabetic_data.csv in the app folder to enable lookup.")

elif page == "Unlearn":
    st.markdown("## SISA Machine Unlearning")
    st.caption("Enter Encounter IDs to purge them. Only affected shards are retrained.")

    if "merkle_root" not in st.session_state:
        st.session_state["merkle_root"] = "Fetching..."
        status_res = call_get(STATUS_URL, timeout=20)
        if status_res:
            st.session_state["merkle_root"] = status_res.get("merkle_root") or "Not trained"

    root_placeholder = st.empty()

    def render_root_banner(root: str):
        display = root[:40] + "..." if root and len(root) > 40 else root
        root_placeholder.markdown(f"""
        <div class='sisa-card' style='display:flex;justify-content:space-between;align-items:center;padding:12px 20px;'>
          <span style='font-size:13px; font-weight:600; color:var(--text);'>System Merkle Root</span>
          <code style='color:var(--accent); background:rgba(0,0,0,0.3); padding:4px 10px; border-radius:6px; border:1px solid var(--border); font-size:12px;'>{display}</code>
        </div>
        """, unsafe_allow_html=True)

    render_root_banner(st.session_state["merkle_root"])

    local_df = load_local_dataset()
    if local_df is not None:
        st.markdown("#### Active Records")
        display_cols = ["encounter_id", "patient_nbr", "age", "gender", "race",
                        "time_in_hospital", "num_medications", "readmitted"]
        available = [c for c in display_cols if c in local_df.columns]
        st.dataframe(
            local_df[available].head(200),
            use_container_width=True,
            hide_index=True,
            height=260,
        )

    st.markdown("---")
    st.markdown("#### Target Purge")

    with st.container(border=True):
        ids_raw = st.text_area(
            "Encounter ID(s) to purge",
            placeholder="Enter IDs separated by commas or new lines",
            height=90,
        )
        purge_btn = st.button("Execute Unlearning Protocol", type="primary", use_container_width=True)

    if purge_btn:
        raw_parts  = ids_raw.replace(",", "\n").split()
        target_ids = [p.strip() for p in raw_parts if p.strip().isdigit()]
        
        if not target_ids:
            st.warning("Please enter valid numeric Encounter IDs.")
            st.stop()

        before_probs_map = {}
        if local_df is not None:
            for eid in target_ids:
                row_df = local_df[local_df["encounter_id"] == int(eid)]
                if not row_df.empty:
                    res_b = call_post(CLASSIFY_URL, {"csv_b64": df_to_b64(row_df.head(1))})
                    if res_b and res_b.get("status") == "ok":
                        before_probs_map[eid] = res_b["predictions"][0]["probabilities"]

        hash_before = st.session_state["merkle_root"]

        with st.status("Executing SISA Unlearning...", expanded=True) as status_box:
            unlearn_res = call_post(UNLEARN_URL, {"encounter_ids": target_ids}, timeout=3600)
            if unlearn_res and unlearn_res.get("status") == "ok":
                status_box.update(label="Unlearning Complete", state="complete", expanded=False)
            else:
                status_box.update(label="Unlearning Failed", state="error", expanded=True)
                st.stop()

        hash_after = unlearn_res.get("merkle_root_after", "N/A")
        st.session_state["merkle_root"] = hash_after
        render_root_banner(hash_after)

        st.success(f"Purged {len(target_ids)} records. Shards retrained: {unlearn_res.get('shards_retrained', [])}")

        st.markdown("### Empirical Unlearning Proofs")

        st.markdown("#### 1. Merkle Root Integrity")
        mc1, mc2 = st.columns(2)
        with mc1:
            st.markdown(f"""
            <div class='cmp-card' style='border-top:3px solid var(--danger);'>
              <div class='field-label'>Pre-Purge Root</div>
              <div class='hash-code'>{hash_before}</div>
            </div>
            """, unsafe_allow_html=True)
        with mc2:
            st.markdown(f"""
            <div class='cmp-card' style='border-top:3px solid var(--accent); background:rgba(0,232,200,0.04);'>
              <div class='field-label' style='color:var(--accent);'>Post-Purge Root</div>
              <div class='hash-code' style='color:var(--accent);'>{hash_after}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("#### 2. Shard Retraining Log")
        shards_hit = unlearn_res.get("shards_retrained", [])
        remaining  = unlearn_res.get("remaining_records_in_shards", {})
        
        cols = st.columns(len(shards_hit) if shards_hit else 1)
        for i, s in enumerate(shards_hit):
            with cols[i]:
                n = remaining.get(str(s), "?")
                st.markdown(f"""
                <div class='cmp-card' style='border-top:3px solid var(--accent);'>
                  <div class='field-label'>Shard {s}</div>
                  <div class='big-num' style='color:var(--accent);'>{n}</div>
                  <div style='color:var(--muted); font-size:12px;'>records remaining</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("#### 3. Membership Inference Attack Verification")
        for eid in target_ids:
            shard_hit = unlearn_res.get("shards_retrained", [])
            if not shard_hit: continue
            shard_id = shard_hit[0]

            with st.spinner(f"Verifying unlearning for {eid}..."):
                mia_res = call_post(VERIFY_URL, {"encounter_id": int(eid), "shard_id": int(shard_id)}, timeout=180)

            if not mia_res or mia_res.get("status") != "ok":
                st.error("Verification failed.")
                continue

            verdict      = mia_res["verdict"]
            forget_score = mia_res["forget_score"]
            t_loss       = mia_res["target_loss"]
            m_mean       = mia_res["member_mean"]
            m_std        = mia_res["member_std"]
            h_mean       = mia_res["holdout_mean"]
            h_std        = mia_res["holdout_std"]

            v_color = "var(--accent)" if verdict == "FORGOTTEN" else "var(--danger)"
            st.markdown(f"""
            <div class='sisa-card' style='text-align:center; border-top: 3px solid {v_color};'>
              <div class='field-label'>MIA Verdict</div>
              <div style='font-size:32px; font-weight:800; color:{v_color}; letter-spacing:-1px;'>
                {verdict}
              </div>
              <div style='color:var(--muted); font-size:13px; margin-top:6px;'>
                Forget score: <b style='color:{v_color};'>{forget_score:.2f}</b>
              </div>
            </div>
            """, unsafe_allow_html=True)

            lc1, lc2, lc3 = st.columns(3)
            metrics = [("Member Loss", m_mean, m_std, "var(--danger)"), ("Target Loss", t_loss, None, v_color), ("Holdout Loss", h_mean, h_std, "var(--muted)")]
            for col, (title, val, std, color) in zip([lc1, lc2, lc3], metrics):
                with col:
                    std_line = f"<div style='color:var(--muted);font-size:11px;'>± {std:.4f}</div>" if std is not None else ""
                    st.markdown(f"""
                    <div class='cmp-card' style='border-top: 3px solid {color};'>
                      <div class='field-label'>{title}</div>
                      <div class='big-num' style='color:{color}; font-size:30px;'>{val:.4f}</div>
                      {std_line}
                    </div>
                    """, unsafe_allow_html=True)

            lo, hi = min(m_mean, h_mean, t_loss) - 0.1, max(m_mean, h_mean, t_loss) + 0.1
            rng = hi - lo + 1e-8
            def pct(v): return round((v - lo) / rng * 100, 1)

            st.markdown(f"""
            <div style='position:relative; height:48px; background:rgba(18,30,60,0.6);
                        border-radius:10px; border:1px solid var(--border); margin: 8px 0 4px;'>
              <div style='position:absolute; left:{pct(m_mean)}%; top:0; bottom:0; width:3px; background:var(--danger);'></div>
              <div style='position:absolute; left:{pct(h_mean)}%; top:0; bottom:0; width:3px; background:var(--muted);'></div>
              <div style='position:absolute; left:{pct(t_loss)}%; top:0; bottom:0; width:4px; background:{v_color}; box-shadow:0 0 8px {v_color};'></div>
            </div>
            """, unsafe_allow_html=True)

elif page == "System Status":
    st.markdown("## System Status")
    st.caption("Live view of SISA model health and shard state.")

    if st.button("Refresh Status"):
        st.cache_data.clear()

    with st.spinner("Fetching status..."):
        res = call_get(STATUS_URL, timeout=30)

    if res:
        status = res.get("status", "unknown")
        root   = res.get("merkle_root") or "N/A"
        total  = res.get("total_records", 0)
        shards = res.get("shard_status", {})

        m1, m2, m3 = st.columns(3)
        with m1:
            color = "var(--accent)" if status == "trained" else "var(--danger)"
            st.markdown(f"<div class='sisa-card' style='text-align:center;'><div class='field-label'>System State</div><div style='font-size:28px; font-weight:800; color:{color};'>{status.upper()}</div></div>", unsafe_allow_html=True)
        with m2:
            st.markdown(f"<div class='sisa-card' style='text-align:center;'><div class='field-label'>Active Records</div><div style='font-size:28px; font-weight:800; color:var(--text);'>{total:,}</div></div>", unsafe_allow_html=True)
        with m3:
            healthy = sum(1 for v in shards.values() if v == "trained")
            col = "var(--accent)" if healthy == len(shards) else "var(--warn)"
            st.markdown(f"<div class='sisa-card' style='text-align:center;'><div class='field-label'>Shards Healthy</div><div style='font-size:28px; font-weight:800; color:{col};'>{healthy}/{len(shards)}</div></div>", unsafe_allow_html=True)

        st.markdown("#### Merkle Root")
        st.markdown(f"<div class='hash-code'>{root}</div>", unsafe_allow_html=True)

        st.markdown("#### Shard Health")
        shard_rows = [{"Shard": name, "State": state} for name, state in shards.items()]
        st.dataframe(pd.DataFrame(shard_rows), use_container_width=True, hide_index=True)
    else:
        st.error("Could not reach the backend.")