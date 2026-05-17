"""
drift_detection.py
------------------
Detects feature distribution shift between a reference window
(historical training period) and a current window (recent production).

Detection uses the two-sample Kolmogorov-Smirnov test via
scipy.stats.ks_2samp. A feature is flagged when p-value < 0.05.

Only six features receive synthetic perturbations, keeping the
overall drift rate at ~15-30% — realistic for a 30-60 day window.

Outputs:
  reports/drift_summary.csv
  reports/drift_summary.json
  reports/data_drift_report.html

Run:
  python -m src.drift_detection
"""

import os

import numpy as np
import pandas as pd
from scipy import stats

from src.data_loader import get_reference_current_split, load_raw_data
from src.utils import ensure_dirs, save_csv, save_json

REPORTS_DIR     = "reports"
DRIFT_CSV_PATH  = os.path.join(REPORTS_DIR, "drift_summary.csv")
DRIFT_JSON_PATH = os.path.join(REPORTS_DIR, "drift_summary.json")
DRIFT_HTML_PATH = os.path.join(REPORTS_DIR, "data_drift_report.html")
P_VALUE_THRESHOLD = 0.05

# Six targeted features with modest perturbations to hit ~15-30% drift rate
DRIFT_TARGETS: dict = {
    "V1":     {"type": "shift", "magnitude": 0.6},
    "V2":     {"type": "shift", "magnitude": 0.5},
    "Amount": {"type": "scale", "magnitude": 1.8},
    "Time":   {"type": "shift", "magnitude": 0.3},
    "V14":    {"type": "shift", "magnitude": 0.4},
    "V25":    {"type": "noise", "magnitude": 0.5},
}


def simulate_drift(current_df: pd.DataFrame) -> pd.DataFrame:
    df = current_df.copy()
    for col, cfg in DRIFT_TARGETS.items():
        if col not in df.columns:
            continue
        col_std = df[col].std()
        if cfg["type"] == "shift":
            delta = cfg["magnitude"] * col_std
            df[col] = df[col] + delta
            print(f"  [sim] {col}: mean shift +{delta:.4f}")
        elif cfg["type"] == "scale":
            df[col] = df[col] * cfg["magnitude"]
            print(f"  [sim] {col}: scaled x{cfg['magnitude']}")
        elif cfg["type"] == "noise":
            noise = np.random.normal(0, cfg["magnitude"] * col_std, size=len(df))
            df[col] = df[col] + noise
            print(f"  [sim] {col}: noise sigma={cfg['magnitude'] * col_std:.4f}")
    return df


def run_ks_tests(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        c for c in reference.select_dtypes(include=[np.number]).columns
        if c != "Class"
    ]
    rows = []
    for col in numeric_cols:
        ref_vals = reference[col].dropna().values
        cur_vals = current[col].dropna().values
        ks_stat, p_value = stats.ks_2samp(ref_vals, cur_vals)
        rows.append({
            "feature":    col,
            "ks_stat":    round(ks_stat, 6),
            "p_value":    round(p_value, 6),
            "ref_mean":   round(float(np.mean(ref_vals)), 4),
            "cur_mean":   round(float(np.mean(cur_vals)), 4),
            "mean_delta": round(abs(float(np.mean(cur_vals)) - float(np.mean(ref_vals))), 4),
            "drifted":    bool(p_value < P_VALUE_THRESHOLD),
        })
    summary_df = pd.DataFrame(rows)
    n_drifted  = int(summary_df["drifted"].sum())
    drift_rate = round(n_drifted / len(summary_df) * 100, 1)
    print(f"\n[drift] Tested {len(summary_df)} features — "
          f"{n_drifted} drifted ({drift_rate}%) at p < {P_VALUE_THRESHOLD}")
    return summary_df


def _severity(ks: float) -> str:
    return "High" if ks > 0.30 else "Medium" if ks > 0.15 else "Low"


def build_html_report(summary_df: pd.DataFrame, path: str) -> None:
    n_total   = len(summary_df)
    n_drifted = int(summary_df["drifted"].sum())
    drift_pct = round(n_drifted / n_total * 100, 1) if n_total else 0.0

    status_cls  = "status-warn" if n_drifted > 0 else "status-ok"
    status_text = (
        f"{n_drifted} feature(s) show statistically significant distribution "
        f"shift — model retraining may be required"
        if n_drifted > 0
        else "All monitored features are statistically stable"
    )

    row_html = ""
    for _, r in summary_df.iterrows():
        badge = ('<span class="badge-drift">DRIFT</span>' if r["drifted"]
                 else '<span class="badge-ok">stable</span>')
        sev      = _severity(r["ks_stat"]) if r["drifted"] else ""
        row_cls  = "class='row-drift'" if r["drifted"] else ""
        row_html += (
            f"<tr {row_cls}>"
            f"<td class='col-feat'>{r['feature']}</td>"
            f"<td>{r['ks_stat']:.6f}</td><td>{r['p_value']:.6f}</td>"
            f"<td>{r['ref_mean']:.4f}</td><td>{r['cur_mean']:.4f}</td>"
            f"<td>{r['mean_delta']:.4f}</td><td>{badge}</td><td>{sev}</td>"
            f"</tr>\n"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Data Drift Report</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      font-size: 14px; line-height: 1.6;
      color: #1e293b; background: #f1f5f9; padding: 32px 24px;
    }}
    .wrap  {{ max-width: 1080px; margin: 0 auto; }}
    header {{ margin-bottom: 24px; }}
    header h1 {{ font-size: 20px; font-weight: 700; color: #0f172a; }}
    header p  {{ color: #64748b; font-size: 13px; margin-top: 4px; }}
    .status-bar {{
      padding: 11px 16px; border-radius: 6px;
      font-size: 13px; font-weight: 600; margin-bottom: 22px;
    }}
    .status-warn {{ background:#fef3c7; color:#92400e; border-left:4px solid #f59e0b; }}
    .status-ok   {{ background:#d1fae5; color:#065f46; border-left:4px solid #10b981; }}
    .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:26px; }}
    .kpi  {{ background:#fff; border:1px solid #e2e8f0; border-radius:8px; padding:16px 18px; }}
    .kpi .label {{ font-size:11px; font-weight:600; color:#94a3b8;
                   text-transform:uppercase; letter-spacing:.5px; }}
    .kpi .value {{ font-size:26px; font-weight:700; color:#0f172a; margin-top:3px; }}
    .kpi .sub   {{ font-size:12px; color:#64748b; margin-top:2px; }}
    h2 {{ font-size:15px; font-weight:600; margin-bottom:12px; color:#0f172a; }}
    table {{
      width:100%; border-collapse:collapse;
      background:#fff; border:1px solid #e2e8f0; border-radius:8px; overflow:hidden;
    }}
    thead tr {{ background:#0f172a; color:#e2e8f0; }}
    th {{ padding:10px 13px; text-align:left; font-size:12px; font-weight:600; letter-spacing:.3px; }}
    td {{ padding:9px 13px; border-bottom:1px solid #f1f5f9; font-size:13px; }}
    tr:last-child td {{ border-bottom:none; }}
    tr.row-drift {{ background:#fffbeb; }}
    .col-feat {{ font-weight:600; }}
    .badge-drift {{
      background:#fef2f2; color:#dc2626; font-size:11px; font-weight:700;
      padding:2px 7px; border-radius:4px; border:1px solid #fca5a5;
      text-transform:uppercase; letter-spacing:.4px;
    }}
    .badge-ok {{
      background:#f0fdf4; color:#16a34a; font-size:11px; font-weight:600;
      padding:2px 7px; border-radius:4px; border:1px solid #bbf7d0;
    }}
    footer {{ margin-top:32px; font-size:12px; color:#94a3b8; text-align:center; }}
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Data Drift Report — Fraud Detection System</h1>
    <p>KS-test distribution monitoring &nbsp;·&nbsp; Reference vs Current window &nbsp;·&nbsp; p &lt; {P_VALUE_THRESHOLD}</p>
  </header>
  <div class="status-bar {status_cls}">{status_text}</div>
  <div class="kpis">
    <div class="kpi">
      <div class="label">Features Monitored</div>
      <div class="value">{n_total}</div><div class="sub">numeric features</div>
    </div>
    <div class="kpi">
      <div class="label">Drifted</div>
      <div class="value">{n_drifted}</div><div class="sub">p &lt; {P_VALUE_THRESHOLD}</div>
    </div>
    <div class="kpi">
      <div class="label">Drift Rate</div>
      <div class="value">{drift_pct}%</div><div class="sub">of monitored features</div>
    </div>
    <div class="kpi">
      <div class="label">Risk Status</div>
      <div class="value" style="font-size:17px;margin-top:6px;">
        {"ELEVATED" if n_drifted > 0 else "NORMAL"}
      </div>
      <div class="sub">{"retraining recommended" if n_drifted > 3 else "monitor closely" if n_drifted > 0 else "no action required"}</div>
    </div>
  </div>
  <h2>Feature Distribution Analysis</h2>
  <table>
    <thead>
      <tr>
        <th>Feature</th><th>KS Statistic</th><th>p-value</th>
        <th>Ref Mean</th><th>Cur Mean</th><th>Mean Delta</th>
        <th>Status</th><th>Severity</th>
      </tr>
    </thead>
    <tbody>
{row_html}
    </tbody>
  </table>
  <footer>
    Fraud Detection Monitoring System &nbsp;·&nbsp;
    Kolmogorov-Smirnov test (p &lt; {P_VALUE_THRESHOLD})
  </footer>
</div>
</body>
</html>"""

    ensure_dirs(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"[drift] Saved HTML report -> {path}")


def run() -> None:
    ensure_dirs(REPORTS_DIR)
    df = load_raw_data()
    reference_df, current_df = get_reference_current_split(df)

    print("\n[drift] Simulating distribution shift ...")
    current_drifted = simulate_drift(current_df)

    print("\n[drift] Running KS tests ...")
    summary_df = run_ks_tests(reference_df, current_drifted)

    save_csv(summary_df, DRIFT_CSV_PATH)
    save_json({
        "threshold":      P_VALUE_THRESHOLD,
        "n_tested":       int(len(summary_df)),
        "n_drifted":      int(summary_df["drifted"].sum()),
        "drift_rate_pct": round(summary_df["drifted"].mean() * 100, 1),
        "features":       summary_df.to_dict(orient="records"),
    }, DRIFT_JSON_PATH)
    build_html_report(summary_df, DRIFT_HTML_PATH)

    print("\n[drift] Done.\n")


if __name__ == "__main__":
    run()
