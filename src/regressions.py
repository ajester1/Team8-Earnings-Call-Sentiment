"""Step 4. Descriptive statistics and in-sample regressions.

For each outcome (CAR[0,1], CAR[0,4], drift CAR[2,21], volatility change) we
estimate the four benchmark models on a common sample:
  M1 financial controls only
  M2 + Loughran-McDonald tone and uncertainty
  M3 + AI sentiment (FinBERT, plus LLM scores if available)
  M4 + both
Sentiment and controls are winsorized at 1/99% and standardized, so each
coefficient is the effect of a one-standard-deviation change.
Standard errors: heteroskedasticity-robust (HC1). Robustness: firm fixed
effects with firm-clustered standard errors.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from src import config
from src.model_utils import fit_transform, load_panel, sentiment_sets, stars, winsorize_target, write_table

LABELS = {"car_0_1": "CAR[0,+1]", "car_0_4": "CAR[0,+4]", "car_2_21": "Drift CAR[+2,+21]",
          "vol_change": "log(Vol post/pre)"}


def descriptives(df, sets):
    cols = list(config.CAR_WINDOWS) + ["vol_change"] + sets["M4 + LM + AI"]
    d = df[cols].describe(percentiles=[0.25, 0.5, 0.75]).T
    d.index.name = "variable"
    write_table(d[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]], "table1_descriptive_stats")

    sent = [c for c in config.LM_VARS + config.AI_VARS + config.LLM_VARS if c in df and df[c].notna().any()]
    corr = df[sent].corr().round(3)
    corr.index.name = "variable"
    write_table(corr, "table2_sentiment_correlations",
                "Convergent validity: LM and AI tone should be positively correlated.")

    by_sector = df.groupby("sector")[sent].mean().round(3)
    by_sector.index.name = "sector"
    write_table(by_sector, "table3_sentiment_by_sector")

    by_firm = df.groupby("symbol").agg(calls=("year", "size"), first=("call_ts", "min"), last=("call_ts", "max"),
                                       lm_tone_prep=("lm_tone_prep", "mean"), fb_tone_prep=("fb_tone_prep", "mean"),
                                       fb_tone_qa=("fb_tone_qa", "mean"))
    by_firm["first"] = by_firm["first"].dt.date.astype(str)
    by_firm["last"] = by_firm["last"].dt.date.astype(str)
    write_table(by_firm.round(3), "table4_sample_by_firm")


def run_ols(df, y, xs, fe=False):
    X = df[xs]
    if fe:
        X = pd.concat([X, pd.get_dummies(df["symbol"], prefix="fe", drop_first=True, dtype=float)], axis=1)
    X = sm.add_constant(X)
    if fe:
        return sm.OLS(df[y], X).fit(cov_type="cluster", cov_kwds={"groups": df["symbol"].astype("category").cat.codes})
    return sm.OLS(df[y], X).fit(cov_type="HC1")


def regression_tables(df, sets):
    allvars = sets["M4 + LM + AI"]
    summary = []
    for y in config.TARGETS:
        d = df.dropna(subset=[y] + allvars).copy()
        d, _ = fit_transform(d, d.iloc[:0], allvars)
        d[y], _ = winsorize_target(d, d.iloc[:0], y)
        fits = {m: run_ols(d, y, xs) for m, xs in sets.items()}
        fits["M4 firm FE (clustered)"] = run_ols(d, y, allvars, fe=True)
        rows = {}
        for v in ["const"] + allvars:
            rows[v] = [f"{f.params[v]:.4f}{stars(f.pvalues[v])} ({f.tvalues[v]:.2f})" if v in f.params else ""
                       for f in fits.values()]
        rows["N"] = [int(f.nobs) for f in fits.values()]
        rows["R2"] = [f"{f.rsquared:.3f}" for f in fits.values()]
        rows["Adj R2"] = [f"{f.rsquared_adj:.3f}" for f in fits.values()]
        # joint test: do the sentiment variables add explanatory power beyond M1?
        base = fits["M1 Financial only"]
        ftest = []
        for m, f in fits.items():
            extra = [v for v in f.params.index if v in allvars and v not in config.FIN_CONTROLS]
            if not extra:
                ftest.append("")
                continue
            w = f.wald_test(" = 0, ".join(extra) + " = 0", scalar=True)
            ftest.append(f"{w.pvalue:.3f}")
        rows["p(sentiment = 0)"] = ftest
        t = pd.DataFrame(rows, index=list(fits)).T
        t.index.name = LABELS[y]
        write_table(t, f"table5_regression_{y}",
                    "Coefficient (t-stat). All regressors standardized. HC1 robust SEs; last column firm FE "
                    "with firm-clustered SEs (few clusters - interpret with care). *** 1%, ** 5%, * 10%.")
        for m, f in fits.items():
            summary.append({"target": LABELS[y], "model": m, "N": int(f.nobs),
                            "adj_r2": f.rsquared_adj, "r2_gain_vs_M1": f.rsquared - base.rsquared})
    s = pd.DataFrame(summary).set_index("target")
    write_table(s.round(4), "table6_insample_model_comparison")
    return s


def figures(df):
    # 1. average tone through time
    q = df.assign(qtr=df["call_ts"].dt.to_period("Q").dt.to_timestamp()).groupby("qtr")
    fig, ax = plt.subplots(figsize=(9, 4))
    for c, lab in [("lm_tone_prep", "LM tone (prepared)"), ("fb_tone_prep", "FinBERT tone (prepared)"),
                   ("fb_tone_qa", "FinBERT tone (Q&A)")]:
        s = q[c].mean()
        ax.plot(s.index, (s - s.mean()) / s.std(), label=lab)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title("Average earnings-call tone across sample firms (standardized)")
    ax.set_ylabel("z-score")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES / "fig1_tone_over_time.png", dpi=150)
    plt.close(fig)

    # 2. LM vs FinBERT agreement (validation)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    d = df.dropna(subset=["lm_tone_prep", "fb_tone_prep"])
    ax.scatter(d["lm_tone_prep"], d["fb_tone_prep"], s=12, alpha=0.6)
    r = d["lm_tone_prep"].corr(d["fb_tone_prep"])
    ax.set_xlabel("LM dictionary tone (prepared remarks)")
    ax.set_ylabel("FinBERT tone (prepared remarks)")
    ax.set_title(f"Dictionary vs AI tone (corr = {r:.2f})")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "fig2_lm_vs_finbert.png", dpi=150)
    plt.close(fig)


def main():
    df = load_panel()
    sets = sentiment_sets(df)
    descriptives(df, sets)
    s = regression_tables(df, sets)
    figures(df)
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
