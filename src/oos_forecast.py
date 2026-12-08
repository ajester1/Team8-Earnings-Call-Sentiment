"""Step 6. Out-of-sample forecasting and a simple trading rule.

Expanding window by calendar year: to forecast calls in year Y we fit each
model only on calls that happened before Jan 1 of year Y (winsorizing and
standardizing with training-sample statistics). No random train/test split.

Metrics per model and target:
  OOS R^2 = 1 - SSE(model) / SSE(historical mean)    (Campbell-Thompson 2008)
  RMSE, directional hit rate, Clark-West (2007) test vs the nested M1 model

Trading rule (drift target only, the window starts after the reaction):
  at the close of day +1 go long the stock if the forecast drift > 0, short if < 0,
  hedge with the market (we trade the abnormal return), hold to day +21,
  pay TCOST_ROUNDTRIP per trade.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.model_utils import fit_transform, load_panel, sentiment_sets, winsorize_target, write_table


def forecast(df, y, sets):
    allvars = sets["M4 + LM + AI"]
    d = df.dropna(subset=[y] + allvars).copy()
    preds = []
    for year in range(config.OOS_FIRST_TEST_YEAR, d["year"].max() + 1):
        cut = pd.Timestamp(f"{year}-01-01")
        train = d[d["call_ts"] < cut]
        test = d[(d["call_ts"] >= cut) & (d["call_ts"] < pd.Timestamp(f"{year + 1}-01-01"))]
        if len(train) < 40 or test.empty:
            continue
        tr, te = fit_transform(train, test, allvars)
        ytr, _ = winsorize_target(train, test, y)          # winsorize training target only
        out = test[["symbol", "year", "quarter", "call_ts", y]].copy()
        out["Hist. mean"] = ytr.mean()
        for m, xs in sets.items():
            X = np.column_stack([np.ones(len(tr)), tr[xs].to_numpy()])
            beta = np.linalg.lstsq(X, ytr.to_numpy(), rcond=None)[0]
            out[m] = np.column_stack([np.ones(len(te)), te[xs].to_numpy()]) @ beta
        # pure sentiment rule for the strategy: sign of FinBERT Q&A tone vs training median
        out["Tone rule"] = np.where(test["fb_tone_qa"] > train["fb_tone_qa"].median(), 1.0, -1.0) * 1e-4
        preds.append(out)
    return pd.concat(preds, ignore_index=True)


def clark_west(y, f_small, f_big):
    """Clark-West test that the bigger nested model improves MSE. Returns (stat, one-sided p)."""
    f = (y - f_small) ** 2 - ((y - f_big) ** 2 - (f_small - f_big) ** 2)
    t = f.mean() / (f.std(ddof=1) / np.sqrt(len(f)))
    return t, 1 - stats.norm.cdf(t)


def main():
    df = load_panel()
    sets = sentiment_sets(df)
    models = ["Hist. mean"] + list(sets)
    rows, all_preds = [], {}
    for y in config.TARGETS:
        p = forecast(df, y, sets)
        all_preds[y] = p
        actual = p[y].to_numpy()
        sse0 = ((actual - p["Hist. mean"]) ** 2).sum()
        for m in models:
            e = actual - p[m].to_numpy()
            cw, cwp = clark_west(actual, p["M1 Financial only"].to_numpy(), p[m].to_numpy()) \
                if m not in ("Hist. mean", "M1 Financial only") else (np.nan, np.nan)
            rows.append({"target": y, "model": m, "N test": len(p),
                         "OOS R2 %": 100 * (1 - (e ** 2).sum() / sse0),
                         "RMSE %": 100 * np.sqrt((e ** 2).mean()),
                         "Hit rate %": 100 * np.mean(np.sign(p[m]) == np.sign(actual)) if m != "Hist. mean" else np.nan,
                         "CW stat vs M1": cw, "CW p-value": cwp})
    t = pd.DataFrame(rows).set_index("target")
    write_table(t.round(3), "table8_oos_forecasts",
                f"Expanding window, test years {config.OOS_FIRST_TEST_YEAR}+. OOS R2 relative to the "
                "training-sample mean. Clark-West: one-sided test that the model beats M1 (nested).")

    # ---- trading rule on the drift
    p = all_preds["car_2_21"]
    strat_rows, curves = [], {}
    for m in list(sets) + ["Tone rule"]:
        pos = np.sign(p[m].to_numpy())
        r = pos * p["car_2_21"].to_numpy() - config.TCOST_ROUNDTRIP
        t_stat = r.mean() / (r.std(ddof=1) / np.sqrt(len(r)))
        strat_rows.append({"strategy": m, "trades": len(r), "avg return/trade %": 100 * r.mean(),
                           "t-stat": t_stat, "hit rate %": 100 * (r > 0).mean(),
                           "share long %": 100 * (pos > 0).mean()})
        curves[m] = pd.Series(r, index=p["call_ts"]).sort_index().cumsum()
    lo = p["car_2_21"].to_numpy() - config.TCOST_ROUNDTRIP
    strat_rows.append({"strategy": "Always long", "trades": len(lo), "avg return/trade %": 100 * lo.mean(),
                       "t-stat": lo.mean() / (lo.std(ddof=1) / np.sqrt(len(lo))), "hit rate %": 100 * (lo > 0).mean(),
                       "share long %": 100.0})
    curves["Always long"] = pd.Series(lo, index=p["call_ts"]).sort_index().cumsum()
    s = pd.DataFrame(strat_rows).set_index("strategy").round(3)
    write_table(s, "table9_trading_rule",
                f"Market-hedged position from close of day +1 to day +21 after each call; "
                f"{config.TCOST_ROUNDTRIP * 1e4:.0f} bp round-trip cost. Returns are abnormal (vs market model).")

    # ---- figures
    fig, ax = plt.subplots(figsize=(9, 4))
    piv = t.reset_index().pivot(index="model", columns="target", values="OOS R2 %").loc[models]
    piv.plot(kind="bar", ax=ax)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Out-of-sample R² (%)")
    ax.set_title("Out-of-sample R² vs historical-mean benchmark (expanding window)")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "fig5_oos_r2.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    for m, c in curves.items():
        ax.plot(c.index, 100 * c.values, label=m)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("Cumulative abnormal return, sum over trades (%)")
    ax.set_title("Post-call drift trading rule, out of sample")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(config.FIGURES / "fig6_trading_rule.png", dpi=150)
    plt.close(fig)

    pd.concat(all_preds, names=["target"]).to_parquet(config.PROCESSED / "oos_predictions.parquet")
    print(t.round(3).to_string())
    print(s.to_string())


if __name__ == "__main__":
    main()
