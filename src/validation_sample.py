"""Human validation sample (promised in the proposal).

Picks 15 random calls and writes outputs/tables/manual_review_sample.csv with a
short excerpt of each section, the LM / FinBERT / LLM scores, and empty columns
for a team member to rate tone (-1/0/+1) and uncertainty (low/high) by hand.
After rating, rerun with --score to report agreement between humans and each method.
"""
import sys

import pandas as pd

from src import config
from src.model_utils import load_panel

OUT = config.TABLES / "manual_review_sample.csv"


def make():
    sec = pd.read_parquet(config.PROCESSED / "sections.parquet")
    panel = load_panel()
    keys = ["symbol", "year", "quarter"]
    d = sec.merge(panel, on=keys).sample(15, random_state=config.SEED)
    rows = []
    for r in d.itertuples():
        for part in ["prep", "qa"]:
            text = r.prepared if part == "prep" else r.qa
            rows.append({"symbol": r.symbol, "year": r.year, "quarter": r.quarter, "section": part,
                         "excerpt": " ".join(text.split()[:250]),
                         "lm_tone": getattr(r, f"lm_tone_{part}"), "fb_tone": getattr(r, f"fb_tone_{part}"),
                         "llm_tone": getattr(r, f"llm_tone_{part}", None),
                         "human_tone(-1/0/1)": "", "human_uncertainty(low/high)": "", "reviewer": ""})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"Wrote {OUT} - fill in the human_* columns, then run: python -m src.validation_sample --score")


def score():
    d = pd.read_csv(OUT)
    d = d[pd.to_numeric(d["human_tone(-1/0/1)"], errors="coerce").notna()]
    h = d["human_tone(-1/0/1)"].astype(float)
    out = {}
    for c in ["lm_tone", "fb_tone", "llm_tone"]:
        if d[c].notna().any():
            out[c] = {"rank corr with human": d[c].corr(h, method="spearman"), "n": len(d)}
    print(pd.DataFrame(out).T.round(3).to_string())


if __name__ == "__main__":
    score() if "--score" in sys.argv else make()
