"""Threshold explorer. Run: streamlit run app/streamlit_app.py (after make train)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import metrics as M  # noqa: E402

def money(x):
    return f"{'-' if x < 0 else ''}${abs(x)/1e6:,.1f}M"


st.set_page_config(page_title="Credit risk threshold", layout="wide")
REPORTS = ROOT / "reports"
if not (REPORTS / "test_scores.parquet").exists():
    REPORTS = REPORTS / "fixture"
scores = pd.read_parquet(REPORTS / "test_scores.parquet")
meta = json.loads((REPORTS / "metrics.json").read_text())

st.title("Credit risk threshold explorer")
st.caption(f"Data: {meta['data']['source']}. Test set: {meta['data']['n_test']:,} loans issued in 2015. "
           "Values use stated assumptions, not Lending Club economics.")


lgd = st.sidebar.slider("Loss given default (share of principal)", 0.2, 1.0, float(meta["assumptions"]["lgd"]), 0.05)
margin = st.sidebar.slider("Margin on a good loan (share of principal)", 0.02, 0.25, float(meta["assumptions"]["good_margin"]), 0.01)
t = st.sidebar.slider("Decline threshold (predicted PD)", 0.02, 0.50, float(meta["threshold"]["chosen_on_calib_year"]), 0.005)
st.sidebar.write(f"Break even threshold for these assumptions: **{M.theoretical_threshold(lgd, margin):.3f}**")

r = M.evaluate_threshold(scores.y, scores.p, scores.amount, t, lgd, margin)
base = M.evaluate_threshold(scores.y, scores.p, scores.amount, 1.01, lgd, margin)
k = st.columns(4)
k[0].metric("Approval rate", f"{r['approval_rate']:.1%}")
k[1].metric("Default rate, approved", f"{r['default_rate_approved']:.1%}", f"{r['default_rate_approved']-base['default_rate_approved']:+.1%} vs approve all", delta_color="inverse")
k[2].metric("Expected cost (negative is a gain)", money(r['expected_cost']), f"{(r['expected_cost']-base['expected_cost'])/1e6:+,.1f}M vs approve all", delta_color="inverse")
k[3].metric("Net value per $ lent", f"{r['net_value_per_dollar']:.2%}")

sweep = M.threshold_sweep(scores.y, scores.p, scores.amount, lgd, margin)
st.subheader("Expected cost versus threshold")
st.line_chart(sweep.set_index("threshold")[["expected_cost"]] / 1e6)
st.subheader("Score one applicant")
p = st.number_input("Predicted default probability from the model", 0.0, 1.0, 0.12, 0.01)
amt = st.number_input("Loan amount ($)", 1000, 40000, 12000, 500)
ev = amt * ((1 - p) * margin - p * lgd)
st.write(f"Decision at threshold {t:.3f}: **{'Approve' if p < t else 'Decline'}**. Expected value of approving: **${ev:,.0f}**")
st.subheader("Error slices at this threshold")
col = st.radio("Slice by", ["grade", "purpose"], horizontal=True)
st.dataframe(M.slice_report(scores, col, t, lgd, margin, min_n=100).round(3), use_container_width=True)
