"""Step 2a. Loughran-McDonald (2011) dictionary sentiment.

Uses the LM master word list bundled with the pysentiment2 package
(LM.csv: Positive, Negative, Uncertainty flags).

For each section (prepared remarks, Q&A):
  tone        = (positive - negative) / (positive + negative)     in [-1, 1]
  uncertainty = uncertainty words / total words * 100             (% of words)
"""
import os
import re

import pandas as pd

from src import config


def load_lm():
    import pysentiment2
    path = os.path.join(os.path.dirname(pysentiment2.__file__), "static", "LM.csv")
    d = pd.read_csv(path)
    words = lambda col: set(d.loc[d[col] > 0, "Word"].str.upper())
    return {"pos": words("Positive"), "neg": words("Negative"), "unc": words("Uncertainty")}


def score(text, lm):
    toks = re.findall(r"[A-Z]+", (text or "").upper())
    n = len(toks)
    if n == 0:
        return {"tone": float("nan"), "unc": float("nan"), "pos": 0, "neg": 0, "n": 0}
    pos = sum(t in lm["pos"] for t in toks)
    neg = sum(t in lm["neg"] for t in toks)
    unc = sum(t in lm["unc"] for t in toks)
    tone = (pos - neg) / (pos + neg) if pos + neg else 0.0
    return {"tone": tone, "unc": 100 * unc / n, "pos": pos, "neg": neg, "n": n}


def main():
    lm = load_lm()
    df = pd.read_parquet(config.PROCESSED / "sections.parquet")
    rows = []
    for r in df.itertuples():
        p, q = score(r.prepared, lm), score(r.qa, lm)
        rows.append({"symbol": r.symbol, "year": r.year, "quarter": r.quarter,
                     "lm_tone_prep": p["tone"], "lm_unc_prep": p["unc"],
                     "lm_tone_qa": q["tone"], "lm_unc_qa": q["unc"],
                     "lm_pos_prep": p["pos"], "lm_neg_prep": p["neg"],
                     "lm_pos_qa": q["pos"], "lm_neg_qa": q["neg"]})
    out = pd.DataFrame(rows)
    out.to_parquet(config.PROCESSED / "sentiment_lm.parquet", index=False)
    print(f"LM scores for {len(out)} calls")
    print(out[["lm_tone_prep", "lm_tone_qa", "lm_unc_prep", "lm_unc_qa"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
