"""
app.py — Hospital Readmission Risk Assessment Dashboard
Run: streamlit run dashboard/app.py
"""

import os, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import joblib

BASE_DIR   = os.path.dirname(os.path.dirname(__file__))
RAW_PATH   = os.path.join(BASE_DIR, "data", "patient_data.csv")
PRED_PATH  = os.path.join(BASE_DIR, "outputs", "predictions.csv")
FI_PATH    = os.path.join(BASE_DIR, "outputs", "feature_importance.csv")
RES_PATH   = os.path.join(BASE_DIR, "outputs", "model_results.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "readmission_model.pkl")
SCALER_PATH= os.path.join(BASE_DIR, "models", "scaler.pkl")
FEAT_PATH  = os.path.join(BASE_DIR, "models", "feature_cols.pkl")

PALETTE = {"red":"#e74c3c","green":"#2ecc71","blue":"#3498db",
           "orange":"#f39c12","purple":"#9b59b6","teal":"#1abc9c","dark":"#2c3e50"}

DIAGNOSES    = ["Diabetes","Heart Failure","Pneumonia","COPD","Hypertension",
                "Kidney Disease","Sepsis","Stroke","Asthma","Anemia"]
DISCHARGE_TO = ["Home","Home with Care","Skilled Nursing Facility","Rehabilitation","Another Hospital"]
INSURANCE    = ["Medicare","Medicaid","Private","Uninsured"]
ADM_TYPES    = ["Emergency","Urgent","Elective"]
GENDERS      = ["Male","Female"]

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Hospital Readmission Risk", page_icon="🏥", layout="wide")

st.markdown("""
<style>
.metric-card{background:white;border-radius:12px;padding:18px 22px;
  box-shadow:0 2px 12px rgba(0,0,0,0.08);border-left:5px solid;margin-bottom:10px;}
.metric-label{font-size:.78rem;color:#7f8c8d;text-transform:uppercase;letter-spacing:.06em;}
.metric-value{font-size:2rem;font-weight:700;color:#2c3e50;margin:2px 0;}
.metric-sub{font-size:.78rem;color:#95a5a6;}
.risk-high{background:#fdf0f0;border:2px solid #e74c3c;border-radius:12px;padding:20px;text-align:center;}
.risk-med {background:#fef9e7;border:2px solid #f39c12;border-radius:12px;padding:20px;text-align:center;}
.risk-low {background:#eafaf1;border:2px solid #2ecc71;border-radius:12px;padding:20px;text-align:center;}
.risk-label{font-size:2.2rem;font-weight:800;}
.section-header{font-size:1.05rem;font-weight:600;color:#2c3e50;
  border-bottom:2px solid #e74c3c;padding-bottom:5px;margin-bottom:14px;}
</style>
""", unsafe_allow_html=True)


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_all():
    df    = pd.read_csv(RAW_PATH) if os.path.exists(RAW_PATH) else pd.DataFrame()
    preds = pd.read_csv(PRED_PATH) if os.path.exists(PRED_PATH) else pd.DataFrame()
    fi    = pd.read_csv(FI_PATH)   if os.path.exists(FI_PATH)   else pd.DataFrame()
    res   = pd.read_csv(RES_PATH)  if os.path.exists(RES_PATH)  else pd.DataFrame()
    return df, preds, fi, res

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH), joblib.load(FEAT_PATH)
    return None, None, None

df, preds, fi, model_results = load_all()
model, scaler, feat_cols = load_model()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Filters")
    all_dx   = ["All"] + sorted(df["primary_diagnosis"].unique().tolist()) if not df.empty else ["All"]
    sel_dx   = st.selectbox("Diagnosis", all_dx)
    all_ins  = ["All"] + sorted(df["insurance"].unique().tolist()) if not df.empty else ["All"]
    sel_ins  = st.selectbox("Insurance", all_ins)
    age_range= st.slider("Age Range", 18, 95, (18, 95))

# Apply filters
dff = df.copy()
if not dff.empty:
    if sel_dx  != "All": dff = dff[dff["primary_diagnosis"] == sel_dx]
    if sel_ins != "All": dff = dff[dff["insurance"] == sel_ins]
    dff = dff[(dff["age"] >= age_range[0]) & (dff["age"] <= age_range[1])]


# ══════════════════════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.title("🏥 Hospital Readmission Risk Dashboard")
st.markdown(f"**{len(dff):,} patients** after filters | Predicting 30-day readmission risk")
st.markdown("---")

tabs = st.tabs(["📊 Overview", "🤖 Model Performance", "🔬 Risk Predictor"])


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — Overview
# ══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    if dff.empty:
        st.warning("No data. Run generate_data.py first."); st.stop()

    readmit_rate   = dff["readmitted_30days"].mean() * 100
    total_patients = len(dff)
    avg_los        = dff["length_of_stay"].mean()
    avg_age        = dff["age"].mean()
    high_risk_pct  = (dff["num_prior_admissions"] >= 3).mean() * 100

    def kpi(label, val, sub, color):
        st.markdown(f'<div class="metric-card" style="border-color:{color}">'
                    f'<div class="metric-label">{label}</div>'
                    f'<div class="metric-value">{val}</div>'
                    f'<div class="metric-sub">{sub}</div></div>', unsafe_allow_html=True)

    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: kpi("Total Patients",    f"{total_patients:,}",      "In dataset",         PALETTE["blue"])
    with c2: kpi("Readmission Rate",  f"{readmit_rate:.1f}%",     "30-day rate",        PALETTE["red"])
    with c3: kpi("Avg Length of Stay",f"{avg_los:.1f} days",      "Per admission",      PALETTE["orange"])
    with c4: kpi("Avg Patient Age",   f"{avg_age:.0f} yrs",       "Mean age",           PALETTE["purple"])
    with c5: kpi("High Risk Patients",f"{high_risk_pct:.1f}%",    "3+ prior admissions",PALETTE["teal"])

    st.markdown("---")

    # Row 1
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<p class="section-header">📋 Readmission Rate by Diagnosis</p>', unsafe_allow_html=True)
        dx_rate = dff.groupby("primary_diagnosis")["readmitted_30days"].mean().reset_index()
        dx_rate["rate"] = (dx_rate["readmitted_30days"] * 100).round(1)
        dx_rate = dx_rate.sort_values("rate", ascending=True)
        fig = px.bar(dx_rate, x="rate", y="primary_diagnosis", orientation="h",
                     color="rate", color_continuous_scale="RdYlGn_r",
                     labels={"rate":"Readmission Rate (%)","primary_diagnosis":"Diagnosis"})
        fig.update_layout(height=350, margin=dict(l=0,r=0,t=10,b=0),
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<p class="section-header">🏦 Readmission Rate by Insurance</p>', unsafe_allow_html=True)
        ins_rate = dff.groupby("insurance")["readmitted_30days"].mean().reset_index()
        ins_rate["rate"] = (ins_rate["readmitted_30days"] * 100).round(1)
        fig = px.bar(ins_rate.sort_values("rate", ascending=False),
                     x="insurance", y="rate",
                     color="rate", color_continuous_scale="RdYlGn_r",
                     labels={"rate":"Readmission Rate (%)","insurance":"Insurance Type"})
        fig.update_layout(height=350, margin=dict(l=0,r=0,t=10,b=0),
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    # Row 2
    col3, col4 = st.columns(2)

    with col3:
        st.markdown('<p class="section-header">📅 Age vs Readmission Rate</p>', unsafe_allow_html=True)
        dff2 = dff.copy()
        dff2["age_group"] = pd.cut(dff2["age"], bins=[18,30,45,60,75,100],
                                    labels=["18-30","31-45","46-60","61-75","75+"])
        age_r = dff2.groupby("age_group", observed=True)["readmitted_30days"].mean().reset_index()
        age_r["rate"] = (age_r["readmitted_30days"] * 100).round(1)
        fig = px.line(age_r, x="age_group", y="rate", markers=True,
                      labels={"rate":"Readmission Rate (%)","age_group":"Age Group"},
                      color_discrete_sequence=[PALETTE["red"]])
        fig.update_traces(line_width=2.5, marker_size=8)
        fig.update_layout(height=300, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.markdown('<p class="section-header">🚪 Discharge Destination Impact</p>', unsafe_allow_html=True)
        dis_rate = dff.groupby("discharge_to")["readmitted_30days"].mean().reset_index()
        dis_rate["rate"] = (dis_rate["readmitted_30days"] * 100).round(1)
        fig = px.bar(dis_rate.sort_values("rate"),
                     x="rate", y="discharge_to", orientation="h",
                     color="rate", color_continuous_scale="RdYlGn_r",
                     labels={"rate":"Readmission Rate (%)","discharge_to":"Discharge To"})
        fig.update_layout(height=300, margin=dict(l=0,r=0,t=10,b=0),
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    # Length of stay distribution
    st.markdown('<p class="section-header">🛏 Length of Stay Distribution</p>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=dff[dff["readmitted_30days"]==0]["length_of_stay"],
                               name="Not Readmitted", nbinsx=30,
                               marker_color=PALETTE["green"], opacity=0.7))
    fig.add_trace(go.Histogram(x=dff[dff["readmitted_30days"]==1]["length_of_stay"],
                               name="Readmitted", nbinsx=30,
                               marker_color=PALETTE["red"], opacity=0.7))
    fig.update_layout(barmode="overlay", height=280,
                      margin=dict(l=0,r=0,t=10,b=0),
                      xaxis_title="Length of Stay (days)",
                      legend=dict(orientation="h", y=1.05))
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — Model Performance
# ══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    if preds.empty:
        st.warning("Run model_training.py first to see model performance.")
    else:
        # Model comparison
        if not model_results.empty:
            st.markdown('<p class="section-header">🏆 Model Comparison</p>', unsafe_allow_html=True)
            mr = model_results.reset_index().rename(columns={"index":"Model"})
            fig = go.Figure()
            metrics = ["AUC","Accuracy","F1","Precision","Recall"]
            for metric in metrics:
                if metric in mr.columns:
                    fig.add_trace(go.Bar(name=metric, x=mr["Model"], y=mr[metric]))
            fig.update_layout(barmode="group", height=320,
                              margin=dict(l=0,r=0,t=10,b=0),
                              yaxis=dict(range=[0,1]),
                              legend=dict(orientation="h", y=1.05))
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(model_results.round(4), use_container_width=True)

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<p class="section-header">📈 ROC Curve</p>', unsafe_allow_html=True)
            from sklearn.metrics import roc_curve, auc as sk_auc
            fpr, tpr, _ = roc_curve(preds["actual"], preds["probability"])
            roc_auc = sk_auc(fpr, tpr)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=fpr, y=tpr, fill="tozeroy",
                                     fillcolor="rgba(52,152,219,0.15)",
                                     line=dict(color=PALETTE["blue"], width=2.5),
                                     name=f"AUC = {roc_auc:.3f}"))
            fig.add_trace(go.Scatter(x=[0,1], y=[0,1],
                                     line=dict(color="gray", dash="dash"),
                                     name="Random"))
            fig.update_layout(height=340, margin=dict(l=0,r=0,t=10,b=0),
                              xaxis_title="False Positive Rate",
                              yaxis_title="True Positive Rate",
                              legend=dict(x=0.6, y=0.1))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown('<p class="section-header">🎯 Confusion Matrix</p>', unsafe_allow_html=True)
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(preds["actual"], preds["predicted"])
            fig = px.imshow(cm, text_auto=True,
                            x=["Predicted No","Predicted Yes"],
                            y=["Actual No","Actual Yes"],
                            color_continuous_scale="Blues",
                            labels=dict(color="Count"))
            fig.update_layout(height=340, margin=dict(l=0,r=0,t=10,b=0))
            st.plotly_chart(fig, use_container_width=True)

        # Feature importance
        if not fi.empty:
            st.markdown('<p class="section-header">🔑 Feature Importance</p>', unsafe_allow_html=True)
            fi_top = fi.head(15).sort_values("importance", ascending=True)
            fig = px.bar(fi_top, x="importance", y="feature", orientation="h",
                         color="importance", color_continuous_scale="Blues",
                         labels={"importance":"Importance Score","feature":"Feature"})
            fig.update_layout(height=420, margin=dict(l=0,r=0,t=10,b=0),
                              coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

        # Risk distribution
        st.markdown('<p class="section-header">📊 Predicted Risk Distribution</p>', unsafe_allow_html=True)
        col3, col4 = st.columns(2)
        with col3:
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=preds[preds["actual"]==0]["probability"],
                                       name="Not Readmitted", nbinsx=30,
                                       marker_color=PALETTE["green"], opacity=0.7))
            fig.add_trace(go.Histogram(x=preds[preds["actual"]==1]["probability"],
                                       name="Readmitted", nbinsx=30,
                                       marker_color=PALETTE["red"], opacity=0.7))
            fig.update_layout(barmode="overlay", height=280,
                              margin=dict(l=0,r=0,t=10,b=0),
                              xaxis_title="Predicted Probability",
                              legend=dict(orientation="h", y=1.05))
            st.plotly_chart(fig, use_container_width=True)

        with col4:
            risk_counts = preds["risk_level"].value_counts()
            fig = px.pie(values=risk_counts.values, names=risk_counts.index,
                         color=risk_counts.index,
                         color_discrete_map={"Low":PALETTE["green"],
                                             "Medium":PALETTE["orange"],
                                             "High":PALETTE["red"]},
                         hole=0.4)
            fig.update_layout(height=280, margin=dict(l=0,r=0,t=10,b=0))
            st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — Risk Predictor
# ══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown("### 🔬 Patient Risk Assessment Tool")
    st.markdown("Enter patient details below to predict 30-day readmission risk.")

    if model is None:
        st.warning("⚠️ Model not found. Run `python scripts/model_training.py` first.")
    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Demographics**")
            age             = st.number_input("Age", 18, 95, 65)
            gender          = st.selectbox("Gender", GENDERS)
            insurance       = st.selectbox("Insurance", INSURANCE)

        with col2:
            st.markdown("**Clinical Info**")
            diagnosis       = st.selectbox("Primary Diagnosis", DIAGNOSES)
            admission_type  = st.selectbox("Admission Type", ADM_TYPES)
            discharge_to    = st.selectbox("Discharge To", DISCHARGE_TO)
            length_of_stay  = st.number_input("Length of Stay (days)", 1, 60, 5)

        with col3:
            st.markdown("**History & Labs**")
            num_prior       = st.number_input("Prior Admissions", 0, 20, 1)
            num_er          = st.number_input("ER Visits (last year)", 0, 20, 0)
            num_comorbid    = st.number_input("Comorbidities", 0, 10, 1)
            num_meds        = st.number_input("Number of Medications", 0, 20, 3)
            num_proc        = st.number_input("Number of Procedures", 0, 15, 1)

        st.markdown("**Lab Values**")
        lc1, lc2, lc3, lc4, lc5 = st.columns(5)
        with lc1: hba1c      = st.number_input("HbA1c", 4.0, 16.0, 7.0, step=0.1)
        with lc2: creatinine = st.number_input("Creatinine", 0.4, 8.0, 1.0, step=0.1)
        with lc3: hemoglobin = st.number_input("Hemoglobin", 5.0, 18.0, 12.5, step=0.1)
        with lc4: sodium     = st.number_input("Sodium", 120.0, 155.0, 138.0, step=0.5)
        with lc5: bmi        = st.number_input("BMI", 15.0, 55.0, 27.0, step=0.5)

        if st.button("🔍 Predict Readmission Risk", type="primary", use_container_width=True):
            # Encode categoricals the same way as training
            from sklearn.preprocessing import LabelEncoder
            enc_map = {
                "gender":             {"Male":1,"Female":0},
                "insurance":          {"Medicare":2,"Medicaid":1,"Private":3,"Uninsured":4},
                "admission_type":     {"Emergency":0,"Urgent":2,"Elective":1},
                "primary_diagnosis":  {d:i for i,d in enumerate(sorted(DIAGNOSES))},
                "discharge_to":       {d:i for i,d in enumerate(sorted(DISCHARGE_TO))},
                "age_group":          {"18-30":0,"31-45":1,"46-60":2,"61-75":3,"75+":4},
                "race":               {"White":4,"Black":0,"Hispanic":2,"Asian":1,"Other":3},
            }

            age_group_label = ("18-30" if age<=30 else "31-45" if age<=45 else
                               "46-60" if age<=60 else "61-75" if age<=75 else "75+")

            risk_score = (
                num_prior * 2 + num_comorbid * 1.5 + num_er * 1.5 +
                int(length_of_stay > 7) * 2 + int(age >= 65) * 2 +
                int(hba1c > 9) + int(creatinine > 2.0) * 2 + int(hemoglobin < 10)
            )

            input_data = {
                "age": age,
                "num_comorbidities": num_comorbid,
                "num_prior_admissions": num_prior,
                "num_er_visits_last_year": num_er,
                "length_of_stay": length_of_stay,
                "num_medications": num_meds,
                "num_procedures": num_proc,
                "hba1c": hba1c,
                "creatinine": creatinine,
                "hemoglobin": hemoglobin,
                "sodium": sodium,
                "bmi": bmi,
                "risk_score": risk_score,
                "high_hba1c": int(hba1c > 9),
                "high_creatinine": int(creatinine > 2.0),
                "low_hemoglobin": int(hemoglobin < 10),
                "low_sodium": int(sodium < 135),
                "polypharmacy": int(num_meds >= 5),
                "high_utilizer": int(num_prior >= 3 or num_er >= 3),
                "gender_enc":           enc_map["gender"].get(gender, 0),
                "race_enc":             2,
                "insurance_enc":        enc_map["insurance"].get(insurance, 0),
                "admission_type_enc":   enc_map["admission_type"].get(admission_type, 0),
                "primary_diagnosis_enc":enc_map["primary_diagnosis"].get(diagnosis, 0),
                "discharge_to_enc":     enc_map["discharge_to"].get(discharge_to, 0),
                "age_group_enc":        enc_map["age_group"].get(age_group_label, 0),
            }

            try:
                row_df = pd.DataFrame([input_data])[feat_cols]
                row_sc = scaler.transform(row_df)
                prob   = model.predict_proba(row_sc)[0][1]

                st.markdown("---")
                if prob >= 0.6:
                    css, emoji, label = "risk-high", "🔴", "HIGH RISK"
                    color = PALETTE["red"]
                elif prob >= 0.3:
                    css, emoji, label = "risk-med", "🟡", "MEDIUM RISK"
                    color = PALETTE["orange"]
                else:
                    css, emoji, label = "risk-low", "🟢", "LOW RISK"
                    color = PALETTE["green"]

                rc1, rc2, rc3 = st.columns([1,2,1])
                with rc2:
                    st.markdown(f"""
                    <div class="{css}">
                        <div style="font-size:3rem">{emoji}</div>
                        <div class="risk-label" style="color:{color}">{label}</div>
                        <div style="font-size:2rem;font-weight:700;margin-top:8px">{prob*100:.1f}%</div>
                        <div style="color:#7f8c8d;margin-top:4px">Probability of 30-day readmission</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("---")
                st.markdown("#### 🔑 Key Risk Factors for this Patient")
                factors = []
                if num_prior >= 3:       factors.append(("🏥 Multiple prior admissions", f"{num_prior} admissions"))
                if age >= 75:            factors.append(("👴 Advanced age", f"{age} years old"))
                if creatinine > 2.0:     factors.append(("🧪 High creatinine", f"{creatinine} (normal < 1.2)"))
                if hba1c > 9:            factors.append(("🩸 Poor glycemic control", f"HbA1c {hba1c}%"))
                if hemoglobin < 10:      factors.append(("💉 Low hemoglobin", f"{hemoglobin} g/dL"))
                if num_meds >= 5:        factors.append(("💊 Polypharmacy", f"{num_meds} medications"))
                if num_er >= 3:          factors.append(("🚨 Frequent ER visits", f"{num_er} visits/year"))
                if discharge_to == "Home" and prob > 0.4:
                                         factors.append(("🏠 Discharge to home with high risk", "Consider home care"))

                if factors:
                    for factor, detail in factors:
                        st.markdown(f"- **{factor}** — {detail}")
                else:
                    st.success("✅ No major risk factors identified for this patient.")

            except Exception as e:
                st.error(f"Prediction error: {e}")
                st.info("Make sure model_training.py was run successfully.")

st.markdown("---")
st.caption("Hospital Readmission Risk Dashboard  •  Built with Python & Streamlit  •  Healthcare Analytics Portfolio Project")
