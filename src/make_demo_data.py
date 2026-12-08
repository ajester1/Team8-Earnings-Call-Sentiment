"""Synthetic data for testing the pipeline without internet access.

Writes fake transcripts, prices, splits and fundamentals into data/demo_raw/
with a KNOWN relationship: the day-0/+1 abnormal return = 3% x latent tone + noise,
and the post-call drift is pure noise. The pipeline should recover a positive
tone effect on CAR[0,+1] and no out-of-sample skill on the drift.
"""
import json

import numpy as np
import pandas as pd

from src import config

POS = ["We delivered strong growth and record revenue this quarter across every segment.",
       "Our margins improved and demand remains robust, which gives us great momentum.",
       "We are pleased with the excellent performance and achieved our best results ever."]
NEG = ["Revenue declined and we faced weak demand and losses in several markets.",
       "Margins deteriorated because of adverse costs and difficult conditions this quarter.",
       "We experienced disappointing results and a decline in orders that hurt profitability."]
UNC = ["The outlook remains uncertain and results may vary depending on conditions we cannot predict.",
       "There is risk that demand could fluctuate and our assumptions may change."]
NEU = ["Let me now turn to the details of the income statement for the quarter.",
       "Capital expenditures for the period were in line with the plan we described last year."]


def make_turns(tone, rng):
    def para(n):
        out = []
        for _ in range(n):
            u = rng.random()
            pool = POS if u < 0.35 + 0.3 * tone else NEG if u < 0.7 else UNC if u < 0.8 else NEU
            out.append(pool[rng.integers(len(pool))])
        return " ".join(out)
    turns = [{"speaker": "Operator", "text": "Good day and welcome to the earnings conference call."},
             {"speaker": "CEO", "text": para(25)}, {"speaker": "CFO", "text": para(25)},
             {"speaker": "Operator", "text": "We will now begin the question-and-answer session. Our first question comes from the line of an analyst."},
             {"speaker": "Analyst", "text": "Can you talk about demand trends in the quarter and what you expect next year?"},
             {"speaker": "CEO", "text": para(15)}]
    return turns


def main(out_dir=None):
    rng = np.random.default_rng(config.SEED)
    out = out_dir or config.RAW
    out.mkdir(parents=True, exist_ok=True)
    days = pd.bdate_range(config.PRICE_START, config.PRICE_END)
    n = len(days)
    rm = rng.normal(0.0004, 0.011, n)
    px = [pd.DataFrame({"date": days, "ticker": config.MARKET, "adj_close": 100 * np.cumprod(1 + rm),
                        "close": 100 * np.cumprod(1 + rm), "volume": 1e8})]
    vix = 18 + np.cumsum(rng.normal(0, 0.3, n)).clip(-8, 30)
    px.append(pd.DataFrame({"date": days, "ticker": config.VIX, "adj_close": vix, "close": vix, "volume": 0}))
    transcripts, fund = [], []
    for j, t in enumerate(config.TICKERS):
        beta = rng.uniform(0.7, 1.4)
        ri = 0.0002 + beta * rm + rng.normal(0, 0.015, n)
        for year in range(config.START_YEAR, config.END_YEAR + 1):
            for q in range(1, 5):
                if year == config.END_YEAR and q > 2:
                    continue
                call = pd.Timestamp(year, 3 * q, 1) + pd.Timedelta(days=int(rng.integers(20, 40)))
                hour = 17 if rng.random() < 0.5 else 8
                call = call + pd.Timedelta(hours=hour, minutes=30)
                tone = rng.uniform(-1, 1)
                k = days.searchsorted(call.normalize(), side="right" if hour >= 16 else "left")
                if k + 1 < n:
                    ri[k] += 0.03 * tone + rng.normal(0, 0.01)          # reaction on day 0
                transcripts.append({"symbol": t, "year": year, "quarter": q, "date": str(call),
                                    "content": "", "structured_content": json.dumps(make_turns(tone, rng))})
                pe = (call - pd.Timedelta(days=30)).normalize()
                eps0 = rng.uniform(1, 3)
                fund.append({"ticker": t, "period_end": pe, "filed": pe + pd.Timedelta(days=35), "form": "10-Q",
                             "eps": eps0 * (1 + 0.03 * tone + rng.normal(0, 0.10)), "eps_prior": eps0,
                             "rev": 1e9 * (1.05 + 0.01 * tone + rng.normal(0, 0.05)), "rev_prior": 1e9})
        adj = 50 * np.cumprod(1 + ri)
        close = adj.copy()
        px.append(pd.DataFrame({"date": days, "ticker": t, "adj_close": adj, "close": close,
                                "volume": rng.uniform(5e6, 2e7, n)}))
    pd.concat(px).to_parquet(out / "prices.parquet", index=False)
    pd.DataFrame(transcripts).to_parquet(out / "transcripts.parquet", index=False)
    pd.DataFrame(fund).to_parquet(out / "fundamentals.parquet", index=False)
    pd.DataFrame({"date": [pd.Timestamp("2020-08-31")], "ratio": [4.0], "ticker": ["AAPL"]}) \
        .to_parquet(out / "splits.parquet", index=False)
    print(f"Demo data written to {out}")


if __name__ == "__main__":
    main()
