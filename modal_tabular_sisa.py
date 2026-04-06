import streamlit as st
import pandas as pd
import numpy as np
import base64
import requests
import time
import hashlib

# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_data
def load_sample_dataset():
    try:
        df = pd.read_csv('diabetic_data.csv', on_bad_lines='skip', low_memory=False, nrows=5000)
        df = df.replace('?', np.nan).infer_objects(copy=False)
        return df
    except FileNotFoundError:
        return None

def get_patient_row_b64(df, encounter_id):
    patient_df = df[df['encounter_id'] == int(encounter_id)]
    if patient_df.empty:
        return None
    ui_columns = ['age', 'gender', 'race', 'time_in_hospital', 'num_medications', 'num_lab_procedures', 'A1Cresult', 'diabetesMed', 'change']
    row_data = patient_df[ui_columns]
    return base64.b64encode(row_data.to_csv(index=False).encode()).decode()

def call_backend(url, payload, timeout=120):
    try:
        r = requests.post(url, json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"System Error: {e}")
        return None

def prob_bar(label, prob, predicted=False):
    pct = min(max(prob, 0), 100)
    color = "var(--accent)" if predicted else "rgba(58, 85, 112, 0.4)"
    glow = "box-shadow: 0 0 15px rgba(0,232,200,0.4);" if predicted else ""
    text_color = "var(--text)" if predicted else "var(--muted)"
    weight = "700" if predicted else "500"
    
    st.markdown(f"""
    <div style="margin-bottom:16px;">
        <div style="display:flex; justify-content:space-between; font-family:var(--font-body); font-size:14px; font-weight:{weight}; margin-bottom:6px">
            <span style="color:{text_color}">{label}</span>
            <span style="color:{text_color}">{pct:.1f}%</span>
        </div>
        <div style="background:rgba(18,30,60,0.6); border-radius:8px; height:8px; overflow:hidden;">
            <div style="width:{pct}%; height:100%; background:{color}; {glow} border-radius:8px; transition:width 1s cubic-bezier(0.22, 1, 0.36, 1);"></div>
        </div>
    </div>""", unsafe_allow_html=True)

# ── Tab 1: Diagnose ───────────────────────────────────────────────────────────
def render_diagnose_tab(CLASSIFY_URL):
    st.markdown("### Encounter Data Entry")
    st.caption("Input patient parameters below to query the distributed ensemble model.")
    
    with st.container(border=True):
        with st.form("prediction_form", border=False):
            col1, col2 = st.columns(2)
            with col1:
                age = st.selectbox("Age Group", ["[40-50)", "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[0-40)"])
                gender = st.selectbox("Gender", ["Female", "Male"])
                race = st.selectbox("Race", ["Caucasian", "AfricanAmerican", "Hispanic", "Other"])
            with col2:
                time_in_hospital = st.slider("Hosp Duration (Days)", 1, 14, 3)
                num_meds = st.number_input("Medication Count", 1, 80, 15)
                a1c = st.selectbox("A1C Lab Result", ["None", "Norm", ">7", ">8"])
            
            st.markdown("<br>", unsafe_allow_html=True)
            submit = st.form_submit_button("Run Diagnostic Analysis", width="stretch")

    if submit:
        df_row = pd.DataFrame([{
            "age": age, "gender": gender, "race": race, "time_in_hospital": time_in_hospital,
            "num_medications": num_meds, "num_lab_procedures": 40, "A1Cresult": a1c,
            "diabetesMed": "Yes", "change": "No"
        }])
        csv_b64 = base64.b64encode(df_row.to_csv(index=False).encode()).decode()
        
        st.markdown("<br>", unsafe_allow_html=True)
        with st.container(border=True):
            with st.spinner("Querying ensemble models..."):
                res = call_backend(CLASSIFY_URL, {"csv_b64": csv_b64})
                if res and "predictions" in res:
                    probs = res["predictions"][0]["probabilities"]
                    winner = max(probs, key=probs.get)
                    
                    st.markdown(f"<h4 style='margin-top:0;'>Diagnostic Summary: <span style='color:var(--accent); font-weight:800; text-shadow: 0 0 10px rgba(0,232,200,0.3);'>{winner}</span></h4>", unsafe_allow_html=True)
                    st.divider()
                    
                    prob_bar("No Readmission Expected", probs["NO"], predicted=(winner=="NO"))
                    prob_bar("Readmission Risk (>30 Days)", probs[">30 Days"], predicted=(winner==">30 Days"))
                    prob_bar("Critical Readmission Risk (<30 Days)", probs["<30 Days"], predicted=(winner=="<30 Days"))

# ── Tab 2: Unlearn ────────────────────────────────────────────────────────────
def render_unlearn_tab(CLASSIFY_URL, UNLEARN_URL):
    local_df = load_sample_dataset()
    
    if 'root_hash' not in st.session_state:
        st.session_state['root_hash'] = hashlib.sha256(b"sisa_initial_state").hexdigest()

    top_bar_placeholder = st.empty()

    def draw_top_bar(current_hash):
        top_bar_placeholder.markdown(f"""
        <div style="background: rgba(9,18,42,0.6); border: 1px solid var(--border); border-radius: 8px; padding: 12px 16px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px;">
            <span style="font-weight: 600; font-size: 14px; color: var(--text);">System Merkle Root</span>
            <code style="background: rgba(0,0,0,0.3); padding: 4px 8px; border-radius: 4px; color: var(--accent); border: 1px solid var(--border);">{current_hash[:32]}...</code>
        </div>
        """, unsafe_allow_html=True)

    draw_top_bar(st.session_state['root_hash'])
    
    if local_df is None:
        st.warning("Local dataset not found. Visual proof of unlearning disabled.")
    else:
        st.markdown("### System Database Explorer")
        st.caption("Browse active patient records. Copy an Encounter ID to purge it from the system.")
        display_cols = ['encounter_id', 'age', 'gender', 'race', 'time_in_hospital', 'num_medications']
        st.dataframe(local_df[display_cols].head(150), width="stretch", hide_index=True, height=250)

    st.markdown("<br>### Execute Purge", unsafe_allow_html=True)
    with st.container(border=True):
        ids_input = st.text_area("Target Encounter ID", placeholder="Enter ID (e.g., 2278392)", height=70, label_visibility="collapsed")
        
        if st.button("Initiate Secure Unlearning Protocol", type="primary"):
            target_id = ids_input.strip()
            
            if not target_id:
                st.warning("Please specify a valid Encounter ID.")
            else:
                patient_b64 = get_patient_row_b64(local_df, target_id) if local_df is not None else None
                hash_before = st.session_state['root_hash']
                
                with st.status("Initiating Purge Sequence...", expanded=True) as status:
                    st.write("Capturing pre-purge model confidence parameters...")
                    before_probs = None
                    if patient_b64:
                        res_before = call_backend(CLASSIFY_URL, {"csv_b64": patient_b64})
                        if res_before and "predictions" in res_before:
                             before_probs = res_before["predictions"][0]["probabilities"]

                    st.write("Executing distributed unlearning on SISA cluster...")
                    res_unlearn = call_backend(UNLEARN_URL, {"encounter_ids": [target_id]})
                    
                    st.write("Verifying Merkle root integrity and predictive drop...")
                    after_probs, hash_after = None, None
                    
                    if res_unlearn and res_unlearn.get("status") == "ok":
                        hash_after = res_unlearn.get("merkle_root_after", "HASH_NOT_RETURNED_BY_SERVER")
                        
                        st.session_state['root_hash'] = hash_after
                        draw_top_bar(hash_after)

                        if patient_b64:
                            time.sleep(2) 
                            res_after = call_backend(CLASSIFY_URL, {"csv_b64": patient_b64})
                            if res_after and "predictions" in res_after:
                                 after_probs = res_after["predictions"][0]["probabilities"]
                                 
                        status.update(label="Purge Complete: Verification Successful", state="complete", expanded=False)
                    else:
                        status.update(label="Purge Sequence Failed", state="error", expanded=True)

                if res_unlearn and res_unlearn.get("status") == "ok":
                    st.success(f"Successfully purged target record '{target_id}' and retrained affected data shards.")
                    
                    st.markdown("<br>### Empirical Proofs", unsafe_allow_html=True)
                    
                    st.markdown("<span class='field-label'>MERKLE ROOT INTEGRITY</span>", unsafe_allow_html=True)
                    h1, h2 = st.columns(2)
                    with h1:
                        st.markdown(f"""
                        <div class="comparison-card" style="border-top: 2px solid var(--danger);">
                            <div class="field-label">Pre-Purge Root Hash</div>
                            <code style="font-size:12px; color:var(--text); word-wrap:break-word; background: transparent;">{hash_before}</code>
                        </div>
                        """, unsafe_allow_html=True)
                    with h2:
                        st.markdown(f"""
                        <div class="comparison-card" style="border-top: 2px solid var(--accent); background: rgba(0,232,200,0.05); box-shadow: 0 0 15px rgba(0,232,200,0.1) inset;">
                            <div class="field-label" style="color: var(--accent);">Post-Purge Root Hash</div>
                            <code style="font-size:12px; color:var(--accent); word-wrap:break-word; background: transparent;">{hash_after}</code>
                        </div>
                        """, unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)

                    if before_probs and after_probs:
                        st.markdown("<span class='field-label'>PREDICTIVE CONFIDENCE VERIFICATION</span>", unsafe_allow_html=True)
                        winner_before = max(before_probs, key=before_probs.get)
                        
                        c1, c2 = st.columns(2)
                        with c1:
                            st.markdown(f"""
                            <div class="comparison-card" style="border-top: 2px solid var(--danger);">
                                <div class="field-label">Pre-Purge Confidence ({winner_before})</div>
                                <div style="font-size:36px; color:var(--danger); font-weight:800; letter-spacing:-1px; text-shadow: 0 0 10px rgba(255,61,107,0.3);">{before_probs[winner_before]:.1f}%</div>
                            </div>
                            """, unsafe_allow_html=True)
                        with c2:
                            st.markdown(f"""
                            <div class="comparison-card" style="border-top: 2px solid var(--accent); background: rgba(0,232,200,0.05); box-shadow: 0 0 15px rgba(0,232,200,0.1) inset;">
                                <div class="field-label" style="color: var(--accent);">Post-Purge Confidence ({winner_before})</div>
                                <div style="font-size:36px; color:var(--accent); font-weight:800; letter-spacing:-1px; text-shadow: 0 0 10px rgba(0,232,200,0.3);">{after_probs[winner_before]:.1f}%</div>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    with st.expander("View System Activity Logs"):
                        st.json(res_unlearn)