"""Shared helpers for the regression and forecasting steps."""
import numpy as np
import pandas as pd

from src import config


def load_panel():
    df = pd.read_parquet(config.PROCESSED / "panel.parquet")
    df["call_ts"] = pd.to_datetime(df["call_ts"])
    return df


def sentiment_sets(df):
    """Variable lists for the benchmark models, using LLM scores only if they exist."""
    ai = list(config.AI_VARS)
    if all(c in df and df[c].notna().mean() > 0.8 for c in config.LLM_VARS):
        ai += config.LLM_VARS
    fin = list(config.FIN_CONTROLS)
    return {
        "M1 Financial only": fin,
        "M2 + LM dictionary": fin + config.LM_VARS,
        "M3 + AI (FinBERT/LLM)": fin + ai,
        "M4 + LM + AI": fin + config.LM_VARS + ai,
    }


def fit_transform(train, test, cols):
    """Winsorize and z-score using TRAINING data only, then apply to both sets.

    Fitting the cut-offs and scaling on the training sample keeps the
    out-of-sample test free of look-ahead information.
    """
    train, test = train.copy(), test.copy()
    for c in cols:
        lo, hi = train[c].quantile(config.WINSOR[0]), train[c].quantile(config.WINSOR[1])
        mu, sd = train[c].clip(lo, hi).mean(), train[c].clip(lo, hi).std()
        sd = sd if sd > 0 else 1.0
        train[c] = (train[c].clip(lo, hi) - mu) / sd
        test[c] = (test[c].clip(lo, hi) - mu) / sd
    return train, test


def winsorize_target(train, test, y):
    lo, hi = train[y].quantile(config.WINSOR[0]), train[y].quantile(config.WINSOR[1])
    return train[y].clip(lo, hi), test[y].clip(lo, hi)


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def write_table(df, name, note=""):
    """Save a table as CSV and as a Markdown file for the report/README."""
    df.to_csv(config.TABLES / f"{name}.csv")
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [str(idx)] + ["" if (isinstance(v, float) and np.isnan(v)) else
                              (f"{v:.4f}" if isinstance(v, float) else str(v)) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    if note:
        lines += ["", note]
    (config.TABLES / f"{name}.md").write_text("\n".join(lines) + "\n")
