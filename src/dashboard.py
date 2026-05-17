"""
dashboard.py
------------
All Streamlit rendering logic. app.py imports from here and stays thin.
"""

import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.utils import load_csv_safe, load_json_safe

METRICS_PATH    = os.path.join("reports", "model_metrics.csv")
DRIFT_CSV_PATH  = os.path.join("reports", "drift_summary.csv")
DRIFT_JSON_PATH = os.path.join("reports", "drift_summary.json")
DRIFT_HTML_PATH = os.path.join("reports", "data_drift_report.html")
ROC_PATH        = os.path.join("reports", "roc_curve_data.csv")
PR_PATH         = os.path.join("reports", "pr_curve_data.csv")
PROBA_PATH      = os.path.join("reports", "pred_probas.csv")


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_metrics() -> pd.DataFrame:
    try:
        return load_csv_safe(METRICS_PATH, "Model metrics")
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()


def load_drift_summary() -> pd.DataFrame:
    try:
        return load_csv_safe(DRIFT_CSV_PATH, "Drift summary")
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()


def load_drift_json() -> dict:
    try:
        return load_json_safe(DRIFT_JSON_PATH, "Drift JSON")
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()


def _load_csv_optional(path: str) -> "pd.DataFrame | None":
    return pd.read_csv(path) if os.path.exists(path) else None


def load_html_report() -> "str | None":
    if not os.path.exists(DRIFT_HTML_PATH):
        return None
    with open(DRIFT_HTML_PATH, "r", encoding="utf-8") as f:
        return f.read()


# ---------------------------------------------------------------------------
# Best-model selection
# ---------------------------------------------------------------------------

def _best_row(metrics_df: pd.DataFrame) -> pd.Series:
    """PR-AUC primary, F1 tiebreaker — better than ROC-AUC on imbalanced data."""
    return metrics_df.loc[
        metrics_df[["pr_auc", "f1"]].apply(tuple, axis=1).idxmax()
    ]


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

def inject_css() -> None:
    st.markdown("""
    <style>
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
                     Helvetica, Arial, sans-serif;
    }
    section[data-testid="stSidebar"] { background: #0f172a; }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label { color: #94a3b8 !important; }
    section[data-testid="stSidebar"] .stRadio label {
        color: #cbd5e1 !important; font-size: 13px;
    }
    div[data-testid="metric-container"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 16px 20px;
    }
    div[data-testid="metric-container"] label {
        font-size: 11px !important; font-weight: 600 !important;
        color: #94a3b8 !important; text-transform: uppercase; letter-spacing: 0.5px;
    }
    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        font-size: 26px !important; font-weight: 700 !important; color: #0f172a !important;
    }
    h2 { font-size: 18px !important; font-weight: 700 !important; color: #0f172a !important; }
    .info-box {
        background: #f8fafc; border-left: 3px solid #3b82f6;
        padding: 11px 15px; border-radius: 4px;
        font-size: 13px; color: #475569; margin-bottom: 18px; line-height: 1.6;
    }
    .badge-elevated {
        display: inline-block; background: #fef2f2; color: #dc2626;
        font-size: 12px; font-weight: 700; padding: 3px 10px;
        border-radius: 4px; border: 1px solid #fca5a5; letter-spacing: 0.4px;
    }
    .badge-normal {
        display: inline-block; background: #f0fdf4; color: #16a34a;
        font-size: 12px; font-weight: 700; padding: 3px 10px;
        border-radius: 4px; border: 1px solid #bbf7d0; letter-spacing: 0.4px;
    }
    </style>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page: Overview
# ---------------------------------------------------------------------------

def render_overview(metrics_df: pd.DataFrame,
                    drift_df: pd.DataFrame,
                    drift_json: dict) -> None:
    best       = _best_row(metrics_df)
    n_drifted  = drift_json.get("n_drifted", int(drift_df["drifted"].sum()))
    n_tested   = drift_json.get("n_tested",  len(drift_df))
    drift_rate = drift_json.get("drift_rate_pct",
                                round(n_drifted / n_tested * 100, 1))
    risk_cls   = "badge-elevated" if n_drifted > 0 else "badge-normal"
    risk_label = "ELEVATED" if n_drifted > 0 else "NORMAL"

    st.markdown(
        "<div class='info-box'>"
        "Monitoring compares incoming transaction feature distributions against "
        "the historical reference baseline. Statistically significant shifts may "
        "indicate emerging fraud patterns or model performance degradation."
        "</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Best Model",       best["model"])
    c2.metric("ROC-AUC",          f"{best['roc_auc']:.4f}")
    c3.metric("PR-AUC",           f"{best['pr_auc']:.4f}")
    c4.metric("F1 Score",         f"{best['f1']:.4f}")
    c5.metric("Features Drifted", f"{n_drifted} / {n_tested}")
    c6.metric("Drift Rate",       f"{drift_rate:.1f}%")

    st.markdown(
        f"<div style='margin:8px 0 20px;'>Risk status: "
        f"<span class='{risk_cls}'>{risk_label}</span></div>",
        unsafe_allow_html=True,
    )

    col_l, col_r = st.columns(2)
    with col_l:
        _chart_model_comparison(metrics_df)
    with col_r:
        _chart_drift_ks_bars(drift_df)


# ---------------------------------------------------------------------------
# Page: Model Monitoring
# ---------------------------------------------------------------------------

def render_model_section(metrics_df: pd.DataFrame) -> None:
    best = _best_row(metrics_df)

    st.markdown(
        "<div class='info-box'>"
        "On highly imbalanced datasets (fraud rate ~0.17%), <strong>PR-AUC</strong> "
        "is the primary evaluation metric. A model with high ROC-AUC but low PR-AUC "
        "may still miss most fraud cases. F1 balances precision and recall on the "
        "minority class. Best-model selection uses PR-AUC primary, F1 as tiebreaker."
        "</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Best Model", best["model"])
    c2.metric("PR-AUC",     f"{best['pr_auc']:.4f}")
    c3.metric("ROC-AUC",    f"{best['roc_auc']:.4f}")
    c4.metric("F1 Score",   f"{best['f1']:.4f}")
    c5.metric("Recall",     f"{best['recall']:.4f}")

    st.markdown("<br/>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Model Comparison")
        display_cols = ["model", "roc_auc", "pr_auc", "precision", "recall", "f1"]
        st.dataframe(
            metrics_df[display_cols]
            .style.format({c: "{:.4f}" for c in display_cols if c != "model"})
            .highlight_max(subset=["pr_auc", "f1", "recall"], color="#dcfce7"),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown(f"<br/>**Confusion Matrix — {best['model']}**",
                    unsafe_allow_html=True)
        cm_df = pd.DataFrame(
            [[int(best["tn"]), int(best["fp"])],
             [int(best["fn"]), int(best["tp"])]],
            index=["Actual: Legitimate", "Actual: Fraud"],
            columns=["Predicted: Legitimate", "Predicted: Fraud"],
        )
        st.dataframe(cm_df, use_container_width=True)

    with col2:
        _chart_roc_curve()
        st.markdown("<br/>", unsafe_allow_html=True)
        _chart_pr_curve()

    st.markdown("<br/>", unsafe_allow_html=True)
    _chart_proba_histogram()


# ---------------------------------------------------------------------------
# Page: Drift Analysis
# ---------------------------------------------------------------------------

def render_drift_section(drift_df: pd.DataFrame, drift_json: dict) -> None:
    n_tested   = drift_json.get("n_tested",  len(drift_df))
    n_drifted  = drift_json.get("n_drifted", int(drift_df["drifted"].sum()))
    threshold  = drift_json.get("threshold", 0.05)
    drift_rate = drift_json.get("drift_rate_pct",
                                round(n_drifted / n_tested * 100, 1))

    st.markdown(
        "<div class='info-box'>"
        "Monitoring incoming transaction distributions helps identify fraud pattern "
        "changes and model degradation over time. The Kolmogorov-Smirnov test compares "
        "feature distributions between the reference window (training period) and the "
        "current production window. Features with p-value below the threshold are flagged."
        "</div>",
        unsafe_allow_html=True,
    )

    if n_drifted > 0:
        st.warning(
            f"Distribution shift detected. {n_drifted} of {n_tested} features "
            f"show statistically significant drift (p < {threshold}). "
            f"Investigate data pipeline changes or consider model retraining."
        )
    else:
        st.success("All monitored features are statistically stable.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Features Monitored", n_tested)
    c2.metric("Drifted",            n_drifted)
    c3.metric("Drift Rate",         f"{drift_rate:.1f}%")
    c4.metric("p-value Threshold",  threshold)

    st.markdown("<br/>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        _chart_drift_ks_bars(drift_df)
    with col2:
        _chart_drift_severity(drift_df)

    st.markdown("<br/>", unsafe_allow_html=True)

    drifted_only = drift_df[drift_df["drifted"]].copy()
    if not drifted_only.empty:
        st.markdown("**Drifted Features**")
        drifted_only["severity"] = drifted_only["ks_stat"].apply(
            lambda k: "High" if k > 0.30 else "Medium" if k > 0.15 else "Low"
        )
        show = ["feature", "ks_stat", "p_value", "ref_mean",
                "cur_mean", "mean_delta", "severity"]
        st.dataframe(
            drifted_only[show].style.format(
                {c: "{:.6f}" for c in show if c not in ("feature", "severity")}
            ),
            use_container_width=True, hide_index=True,
        )

    st.markdown("**All Features**")

    def _hl(row: pd.Series):
        return ["background-color: #fef9c3" if row["drifted"] else ""] * len(row)

    all_cols = ["feature", "ks_stat", "p_value", "ref_mean",
                "cur_mean", "mean_delta", "drifted"]
    st.dataframe(
        drift_df[all_cols].style.apply(_hl, axis=1).format(
            {c: "{:.6f}" for c in all_cols if c not in ("feature", "drifted")}
        ),
        use_container_width=True, hide_index=True,
    )


# ---------------------------------------------------------------------------
# Page: Reports
# ---------------------------------------------------------------------------

def render_download_section() -> None:
    st.markdown(
        "<div class='info-box'>"
        "Download the full drift analysis as a standalone HTML file suitable "
        "for sharing with stakeholders or archiving for audit purposes."
        "</div>",
        unsafe_allow_html=True,
    )
    html = load_html_report()
    if html:
        st.download_button(
            label="Download Drift Report (HTML)",
            data=html,
            file_name="data_drift_report.html",
            mime="text/html",
        )
        st.caption("Regenerated each time `python -m src.drift_detection` is run.")
    else:
        st.warning("Report not found. Run `python -m src.drift_detection` to generate it.")


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _chart_model_comparison(metrics_df: pd.DataFrame) -> None:
    st.markdown("**Model Metrics Comparison**")
    plot_df = (
        metrics_df[["model", "roc_auc", "pr_auc", "f1", "recall"]]
        .melt(id_vars="model", var_name="metric", value_name="score")
    )
    chart = (
        alt.Chart(plot_df)
        .mark_bar()
        .encode(
            x=alt.X("metric:N", axis=alt.Axis(title=None, labelAngle=0)),
            y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(title="Score")),
            color=alt.Color("model:N",
                            scale=alt.Scale(range=["#3b82f6", "#10b981"]),
                            legend=alt.Legend(title=None, orient="top")),
            xOffset="model:N",
            tooltip=["model", "metric",
                     alt.Tooltip("score:Q", format=".4f", title="Score")],
        )
        .properties(height=220)
    )
    st.altair_chart(chart, use_container_width=True)


def _chart_roc_curve() -> None:
    st.markdown("**ROC Curve**")
    roc_df = _load_csv_optional(ROC_PATH)
    if roc_df is None or roc_df.empty:
        st.caption("ROC data missing — re-run model training.")
        return
    sampled  = roc_df.iloc[::max(1, len(roc_df) // 400)].copy()
    baseline = pd.DataFrame({"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]})
    curve = (
        alt.Chart(sampled).mark_line(color="#3b82f6", strokeWidth=2)
        .encode(
            x=alt.X("fpr:Q", title="False Positive Rate",
                    scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("tpr:Q", title="True Positive Rate",
                    scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("fpr:Q", format=".3f", title="FPR"),
                     alt.Tooltip("tpr:Q", format=".3f", title="TPR")],
        )
    )
    diag = (
        alt.Chart(baseline)
        .mark_line(strokeDash=[4, 4], color="#94a3b8", strokeWidth=1)
        .encode(x="fpr:Q", y="tpr:Q")
    )
    st.altair_chart((curve + diag).properties(height=220), use_container_width=True)


def _chart_pr_curve() -> None:
    st.markdown("**Precision-Recall Curve**")
    pr_df = _load_csv_optional(PR_PATH)
    if pr_df is None or pr_df.empty:
        st.caption("PR data missing — re-run model training.")
        return
    pr_df   = pr_df.dropna(subset=["precision", "recall"])
    sampled = pr_df.iloc[::max(1, len(pr_df) // 400)].copy()
    chart = (
        alt.Chart(sampled).mark_line(color="#10b981", strokeWidth=2)
        .encode(
            x=alt.X("recall:Q",    title="Recall",
                    scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("precision:Q", title="Precision",
                    scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("recall:Q",    format=".3f"),
                     alt.Tooltip("precision:Q", format=".3f")],
        )
        .properties(height=220)
    )
    st.altair_chart(chart, use_container_width=True)


def _chart_proba_histogram() -> None:
    st.markdown("**Prediction Probability Distribution**")
    st.caption(
        "Score separation between legitimate and fraud transactions reflects "
        "the model's discriminative power on this imbalanced dataset."
    )
    proba_df = _load_csv_optional(PROBA_PATH)
    if proba_df is None or proba_df.empty:
        st.caption("Probability data missing — re-run model training.")
        return
    proba_df = proba_df.copy()
    proba_df["label"] = proba_df["y_true"].map({0: "Legitimate", 1: "Fraud"})
    chart = (
        alt.Chart(proba_df)
        .mark_bar(opacity=0.72, binSpacing=0)
        .encode(
            x=alt.X("y_proba:Q", bin=alt.Bin(maxbins=40),
                    title="Predicted Fraud Probability"),
            y=alt.Y("count()", title="Transaction Count"),
            color=alt.Color("label:N",
                            scale=alt.Scale(domain=["Legitimate", "Fraud"],
                                            range=["#3b82f6", "#ef4444"]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["label:N", "count()"],
        )
        .properties(height=240)
    )
    st.altair_chart(chart, use_container_width=True)


def _chart_drift_ks_bars(drift_df: pd.DataFrame) -> None:
    st.markdown("**Feature KS Statistics**")
    st.caption("Higher KS statistic = greater divergence from reference distribution.")
    plot_df = drift_df.copy()
    plot_df["status"] = plot_df["drifted"].map({True: "Drifted", False: "Stable"})
    plot_df = plot_df.sort_values("ks_stat", ascending=False).head(20)
    chart = (
        alt.Chart(plot_df).mark_bar()
        .encode(
            x=alt.X("ks_stat:Q", title="KS Statistic"),
            y=alt.Y("feature:N", sort="-x", title=None),
            color=alt.Color("status:N",
                            scale=alt.Scale(domain=["Drifted", "Stable"],
                                            range=["#ef4444", "#94a3b8"]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["feature",
                     alt.Tooltip("ks_stat:Q", format=".6f", title="KS Stat"),
                     alt.Tooltip("p_value:Q", format=".6f", title="p-value"),
                     "status"],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, use_container_width=True)


def _chart_drift_severity(drift_df: pd.DataFrame) -> None:
    st.markdown("**Drift Severity Breakdown**")
    st.caption("Severity: High > 0.30, Medium > 0.15, Low <= 0.15 (KS statistic)")
    drifted = drift_df[drift_df["drifted"]].copy()
    if drifted.empty:
        st.info("No drifted features to display.")
        return
    drifted["severity"] = drifted["ks_stat"].apply(
        lambda k: "High" if k > 0.30 else "Medium" if k > 0.15 else "Low"
    )
    counts = (
        drifted["severity"]
        .value_counts()
        .reindex(["High", "Medium", "Low"], fill_value=0)
        .reset_index()
    )
    counts.columns = ["severity", "count"]
    chart = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("severity:N", sort=["High", "Medium", "Low"],
                    title="Severity", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("count:Q", title="Feature Count"),
            color=alt.Color("severity:N",
                            scale=alt.Scale(domain=["High", "Medium", "Low"],
                                            range=["#dc2626", "#f59e0b", "#3b82f6"]),
                            legend=None),
            tooltip=["severity", "count"],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, use_container_width=True)
