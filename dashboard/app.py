"""Interactive dashboard:  streamlit run dashboard/app.py

Reads the files produced by run_all.py, so every number shown comes from the
same reproducible pipeline (no AI-generated narrative inside the app).
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

st.set_page_config(page_title="Earnings Call Sentiment", layout="wide")
st.title("Can AI predict stock performance through earnings-call sentiment?")
st.caption("BMGT347 final project - Loughran-McDonald dictionary vs FinBERT (and optional LLM) sentiment")


@st.cache_data
def load():
    panel = pd.read_parquet(config.PROCESSED / "panel.parquet")
    ar = pd.read_parquet(config.PROCESSED / "event_ar.parquet")
    px_path = config.RAW / "prices.parquet"          # raw data is not committed to GitHub
    prices = pd.read_parquet(px_path) if px_path.exists() else None
    return panel, prices, ar


try:
    panel, prices, ar = load()
except FileNotFoundError:
    st.error("Run `python run_all.py` first - processed data not found.")
    st.stop()

tone_cols = [c for c in ["lm_tone_prep", "lm_tone_qa", "fb_tone_prep", "fb_tone_qa",
                         "llm_tone_prep", "llm_tone_qa"] if c in panel]
outcomes = {"CAR[0,+1]": "car_0_1", "CAR[0,+4]": "car_0_4", "Drift CAR[+2,+21]": "car_2_21",
            "Volatility change": "vol_change"}

with st.sidebar:
    ticker = st.selectbox("Company", sorted(panel["symbol"].unique()))
    measure = st.selectbox("Sentiment measure", tone_cols, index=tone_cols.index("fb_tone_qa")
                           if "fb_tone_qa" in tone_cols else 0)
    outcome = st.selectbox("Market outcome", list(outcomes))

firm = panel[panel["symbol"] == ticker].sort_values("call_ts")
c1, c2, c3 = st.columns(3)
c1.metric("Calls in sample", len(firm))
c2.metric(f"Average {measure}", f"{firm[measure].mean():.3f}")
c3.metric(f"Average {outcome}", f"{100 * firm[outcomes[outcome]].mean():.2f}%"
          if outcome != "Volatility change" else f"{firm['vol_change'].mean():.3f}")

# price chart with call dates (needs data/raw/prices.parquet from run_all.py)
if prices is not None:
    p = prices[prices["ticker"] == ticker]
    fig = go.Figure(go.Scatter(x=p["date"], y=p["adj_close"], name="Adjusted close"))
    for r in firm.itertuples():
        color = "green" if getattr(r, measure) >= panel[measure].median() else "red"
        fig.add_vline(x=r.call_ts, line_color=color, opacity=0.35)
    fig.update_layout(title=f"{ticker} price; vertical lines = calls (green: tone above sample median)",
                      height=350, margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
else:
    # average abnormal-return path for this firm's calls, by tone above/below the sample median
    a = ar.merge(firm[["symbol", "year", "quarter", measure]], on=["symbol", "year", "quarter"])
    a["tone"] = (a[measure] >= panel[measure].median()).map({True: "Above-median tone", False: "Below-median tone"})
    a = a.sort_values("rel_day")
    a["car"] = a.groupby(["year", "quarter"])["ar"].cumsum() * 100
    path = a.groupby(["tone", "rel_day"])["car"].mean().reset_index()
    fig = px.line(path, x="rel_day", y="car", color="tone",
                  title=f"{ticker}: average cumulative abnormal return around calls (%)",
                  labels={"rel_day": "Trading days relative to call", "car": "CAR (%)"})
    fig.add_vline(x=0, line_color="grey")
    fig.update_layout(height=350, margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
ts = firm[["call_ts"] + tone_cols].melt("call_ts", var_name="measure", value_name="tone")
left.plotly_chart(px.line(ts, x="call_ts", y="tone", color="measure", markers=True,
                          title=f"{ticker}: tone by call"), use_container_width=True)
right.plotly_chart(px.scatter(panel, x=measure, y=outcomes[outcome], color="sector", hover_data=["symbol", "year", "quarter"],
                              trendline="ols", trendline_scope="overall",
                              title=f"All firms: {measure} vs {outcome}"), use_container_width=True)

st.subheader("Model comparison (out of sample)")
t = config.TABLES / "table8_oos_forecasts.csv"
if t.exists():
    st.dataframe(pd.read_csv(t), use_container_width=True)
t = config.TABLES / "table9_trading_rule.csv"
if t.exists():
    st.dataframe(pd.read_csv(t), use_container_width=True)

st.subheader(f"{ticker} call-level data")
show = ["call_ts", "year", "quarter", "car_0_1", "car_0_4", "car_2_21", "vol_change", "sue", "rev_growth"] + tone_cols
st.dataframe(firm[[c for c in show if c in firm]].round(4), use_container_width=True)
