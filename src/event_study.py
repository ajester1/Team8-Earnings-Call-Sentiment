"""Step 5. Event study: cumulative abnormal returns around calls, by sentiment tercile.

Calls are sorted into terciles of each tone measure (cut-offs computed within
each calendar year, so firms are compared with same-year calls). We plot the
average CAR from day -10 to +21 for the top and bottom terciles and test the
High-minus-Low difference in CAR[0,+1], CAR[0,+4] and the drift CAR[+2,+21].
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.model_utils import load_panel, write_table

MEASURES = {"lm_tone_prep": "LM tone (prepared)", "lm_tone_qa": "LM tone (Q&A)",
            "fb_tone_prep": "FinBERT tone (prepared)", "fb_tone_qa": "FinBERT tone (Q&A)",
            "llm_tone_prep": "LLM tone (prepared)", "llm_tone_qa": "LLM tone (Q&A)"}


def terciles(df, col):
    return df.groupby("year")[col].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=["Low", "Mid", "High"])
                                             if s.notna().sum() >= 3 else pd.Series(np.nan, index=s.index))


def main():
    df = load_panel()
    ar = pd.read_parquet(config.PROCESSED / "event_ar.parquet")
    measures = {c: l for c, l in MEASURES.items() if c in df and df[c].notna().mean() > 0.5}
    rows = []
    fig, axes = plt.subplots(1, len(measures), figsize=(4.2 * len(measures), 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (col, label) in zip(axes, measures.items()):
        df["grp"] = terciles(df, col)
        m = ar.merge(df[["symbol", "year", "quarter", "grp"]], on=["symbol", "year", "quarter"])
        m = m.sort_values("rel_day")
        m["ar"] = m["ar"].fillna(0)
        start = config.PLOT_WINDOW[0]
        m["car"] = m.groupby(["symbol", "year", "quarter"])["ar"].cumsum()
        path = m.groupby(["grp", "rel_day"], observed=True)["car"].mean().unstack(0) * 100
        for g, style in [("High", "-"), ("Mid", ":"), ("Low", "--")]:
            if g in path:
                ax.plot(path.index, path[g], style, label=g)
        ax.axvline(0, color="grey", lw=0.8)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(label)
        ax.set_xlabel(f"Trading days relative to call (CAR from day {start})")
        for y in config.CAR_WINDOWS:
            hi = df.loc[df["grp"] == "High", y].dropna()
            lo = df.loc[df["grp"] == "Low", y].dropna()
            t, p = stats.ttest_ind(hi, lo, equal_var=False)
            rows.append({"measure": label, "window": y, "High mean %": 100 * hi.mean(),
                         "Low mean %": 100 * lo.mean(), "H-L %": 100 * (hi.mean() - lo.mean()),
                         "t-stat": t, "p-value": p, "N high": len(hi), "N low": len(lo)})
    axes[0].set_ylabel("Average CAR (%)")
    axes[0].legend(title="Tone tercile")
    fig.suptitle("Cumulative abnormal returns around earnings calls, by call tone")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "fig3_car_by_tone_tercile.png", dpi=150)
    plt.close(fig)

    t = pd.DataFrame(rows).set_index("measure").round(4)
    write_table(t, "table7_event_study_high_minus_low",
                "Welch t-test of High vs Low tone tercile (terciles formed within each year).")

    # scatter of the main AI measure against the announcement reaction
    col = "fb_tone_qa" if "fb_tone_qa" in measures else list(measures)[0]
    d = df.dropna(subset=[col, "car_0_1"])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(d[col], 100 * d["car_0_1"], s=12, alpha=0.6)
    b, a = np.polyfit(d[col], 100 * d["car_0_1"], 1)
    xs = np.linspace(d[col].min(), d[col].max(), 50)
    ax.plot(xs, a + b * xs, color="black")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel(MEASURES[col])
    ax.set_ylabel("CAR[0,+1] (%)")
    ax.set_title(f"Call tone vs announcement reaction (corr = {d[col].corr(d['car_0_1']):.2f})")
    fig.tight_layout()
    fig.savefig(config.FIGURES / "fig4_tone_vs_car.png", dpi=150)
    plt.close(fig)
    print(t.to_string())


if __name__ == "__main__":
    main()
