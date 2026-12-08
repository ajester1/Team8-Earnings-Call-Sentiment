"""Project-wide settings: sample, paths, event windows and model options.

Change things here, not inside the individual scripts.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DEMO = os.environ.get("PROJECT_DEMO") == "1"     # synthetic-data test mode (see run_all.py --demo)
RAW = ROOT / "data" / ("demo_raw" if DEMO else "raw")
PROCESSED = ROOT / "data" / ("demo_processed" if DEMO else "processed")
FIGURES = ROOT / "outputs" / ("demo" if DEMO else "") / "figures"
TABLES = ROOT / "outputs" / ("demo" if DEMO else "") / "tables"
for p in (RAW, PROCESSED, FIGURES, TABLES):
    p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- sample
# 15 large U.S. firms across 8 sectors (proposal: 10-15 firms, several industries)
TICKERS = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology",
    "AMZN": "Consumer Discretionary", "DIS": "Communication Services",
    "GOOGL": "Communication Services",
    "JPM": "Financials", "BAC": "Financials",
    "JNJ": "Health Care", "PFE": "Health Care", "UNH": "Health Care",
    "XOM": "Energy", "WMT": "Consumer Staples", "KO": "Consumer Staples",
    "CAT": "Industrials",
}
MARKET = "SPY"          # market proxy for the market model
VIX = "^VIX"            # market-wide uncertainty control
START_YEAR, END_YEAR = 2018, 2025
PRICE_START = "2016-06-01"   # earlier than the sample so the first estimation window exists
PRICE_END = "2025-12-31"

# Hugging Face transcript dataset (public, S&P 500 calls 2005-2025)
HF_DATASET = "kurry/sp500_earnings_transcripts"

# SEC requires a descriptive User-Agent with a contact email.
# Set it in your terminal before running:  $env:SEC_USER_AGENT="Team BMGT347 yourname@umd.edu"
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "BMGT347 student project contact@example.com")

# ---------------------------------------------------------------- event study
AFTER_CLOSE_HOUR = 16          # calls at/after 4pm ET move the event day to the next trading day
EST_WINDOW = (-250, -30)       # market-model estimation window (trading days relative to day 0)
MIN_EST_OBS = 100
CAR_WINDOWS = {                # name: (start, end) inclusive, trading days relative to day 0
    "car_0_1": (0, 1),         # announcement reaction (2-day window absorbs call-timing noise)
    "car_0_4": (0, 4),         # 5-day reaction
    "car_2_21": (2, 21),       # post-call drift: tradable after the reaction is over
}
PRE_RUNUP = (-20, -2)          # pre-call abnormal return (control)
VOL_POST = (2, 21)             # post-call volatility window
VOL_PRE = (-60, -11)           # pre-call volatility window
PLOT_WINDOW = (-10, 21)        # event-time window for CAR figures

# ---------------------------------------------------------------- sentiment
FINBERT_MODEL = "ProsusAI/finbert"
FINBERT_MAX_SENT = 100   # sentences sampled per section per call (None = all; slower on a laptop)
SEED = 347

# Optional LLM scoring (needs an API key; skipped automatically if none is set)
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "openai")        # "openai" or "anthropic"
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
LLM_MAX_WORDS = 5000     # words per chunk sent to the LLM

# ---------------------------------------------------------------- models
FIN_CONTROLS = ["sue", "rev_growth", "log_dollar_vol", "pre_runup", "vix"]
LM_VARS = ["lm_tone_prep", "lm_tone_qa", "lm_unc_prep", "lm_unc_qa"]
AI_VARS = ["fb_tone_prep", "fb_tone_qa"]                 # FinBERT
LLM_VARS = ["llm_tone_prep", "llm_tone_qa", "llm_unc_prep", "llm_unc_qa"]
TARGETS = ["car_0_1", "car_0_4", "car_2_21", "vol_change"]
OOS_FIRST_TEST_YEAR = 2021     # expanding window: train on all calls before year Y, test on Y
WINSOR = (0.01, 0.99)
TCOST_ROUNDTRIP = 0.0010       # 10 bp per round trip in the trading-rule backtest
