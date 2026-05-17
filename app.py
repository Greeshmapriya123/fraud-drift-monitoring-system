"""
app.py
------
Fraud Detection Monitoring Dashboard — entry point.

Run:
    streamlit run app.py
"""

import streamlit as st

# Must be the first Streamlit call
st.set_page_config(
    page_title="Fraud Detection Monitor",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.dashboard import (
    inject_css,
    load_drift_json,
    load_drift_summary,
    load_metrics,
    render_download_section,
    render_drift_section,
    render_model_section,
    render_overview,
)

inject_css()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<h2 style='color:#f1f5f9;font-size:16px;font-weight:700;"
        "margin-bottom:2px;'>Fraud Detection Monitor</h2>"
        "<p style='color:#475569;font-size:12px;margin-top:0;"
        "margin-bottom:24px;'>ML Model Monitoring System</p>",
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        ["Overview", "Model Monitoring", "Drift Analysis", "Reports"],
        label_visibility="collapsed",
    )

    st.markdown(
        "<hr style='border-color:#1e293b;margin:20px 0;'/>"
        "<p style='color:#334155;font-size:11px;line-height:1.8;'>"
        "<span style='color:#64748b;font-weight:600;'>Drift method</span><br/>"
        "KS test &nbsp;·&nbsp; p &lt; 0.05<br/><br/>"
        "<span style='color:#64748b;font-weight:600;'>Models</span><br/>"
        "Logistic Regression<br/>Random Forest<br/><br/>"
        "<span style='color:#64748b;font-weight:600;'>Selection criterion</span><br/>"
        "PR-AUC + F1"
        "</p>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "<hr style='border-color:#1e293b;margin:20px 0;'/>"
        "<p style='color:#334155;font-size:11px;line-height:1.9;'>"
        "<span style='color:#64748b;font-weight:600;'>Pipeline</span><br/>"
        "<code style='font-size:10px;color:#7dd3fc;'>"
        "python -m src.model_training<br/>"
        "python -m src.drift_detection<br/>"
        "streamlit run app.py"
        "</code></p>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
metrics_df = load_metrics()
drift_df   = load_drift_summary()
drift_json = load_drift_json()

# ---------------------------------------------------------------------------
# Page routing
# ---------------------------------------------------------------------------
if page == "Overview":
    st.markdown("## Monitoring Overview")
    st.caption("Model health at a glance — performance, drift status, and risk assessment")
    render_overview(metrics_df, drift_df, drift_json)

elif page == "Model Monitoring":
    st.markdown("## Model Performance")
    st.caption("Evaluation metrics, ROC curve, Precision-Recall curve, and score distributions")
    render_model_section(metrics_df)

elif page == "Drift Analysis":
    st.markdown("## Feature Drift Analysis")
    st.caption("KS-test distribution monitoring across reference and current production windows")
    render_drift_section(drift_df, drift_json)

elif page == "Reports":
    st.markdown("## Downloadable Reports")
    st.caption("Export drift analysis for audit trails and stakeholder review")
    render_download_section()
