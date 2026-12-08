"""Step 3. Build the event panel: one row per earnings call.

  * event day 0  = first trading day on which the market can react to the call
                   (calls at/after 4pm ET move to the next trading day)
  * abnormal returns from a market model (SPY) estimated on days -250..-30
  * CARs, pre-call run-up, post/pre volatility change
  * financial controls: standardized unexpected earnings (SUE), revenue growth,
    log dollar volume (size/liquidity), VIX on day -1
  * sentiment scores merged on (symbol, year, quarter)

Every control is measured with data available before day 0, except SUE and
revenue growth, which come from the earnings release published with the call.

Outputs: data/processed/panel.parquet and data/processed/event_ar.parquet
"""
import numpy as np
import pandas as pd

from src import config


def event_day(call_ts, trading_days):
    """Index into trading_days of day 0 for a call timestamp."""
    d = call_ts.normalize()
    if call_ts.hour >= config.AFTER_CLOSE_HOUR:
        return trading_days.searchsorted(d, side="right")      # next trading day
    return trading_days.searchsorted(d, side="left")           # same day (or next if holiday)


def market_model(ri, rm):
    ok = ~(np.isnan(ri) | np.isnan(rm))
    if ok.sum() < config.MIN_EST_OBS:
        return np.nan, np.nan
    b, a = np.polyfit(rm[ok], ri[ok], 1)
    return a, b


def unadjust_price(price, date, splits):
    """Undo Yahoo's split adjustment: multiply by every split ratio after `date`."""
    later = splits[splits["date"] > date]["ratio"]
    return price * (later.prod() if len(later) else 1.0)


def load_returns():
    px = pd.read_parquet(config.RAW / "prices.parquet")
    ret = px.pivot(index="date", columns="ticker", values="adj_close").sort_index().pct_change()
    close = px.pivot(index="date", columns="ticker", values="close").sort_index()
    vol = px.pivot(index="date", columns="ticker", values="volume").sort_index()
    days = ret.index[ret[config.MARKET].notna()]
    return ret.loc[days], close.loc[days], vol.loc[days], days


def build_events(calls, ret, close, vol, days, splits, fund):
    lo = min(config.EST_WINDOW[0], config.VOL_PRE[0], config.PLOT_WINDOW[0])
    hi = max(max(w[1] for w in config.CAR_WINDOWS.values()), config.VOL_POST[1], config.PLOT_WINDOW[1])
    rows, ar_rows = [], []
    for c in calls.itertuples():
        k = event_day(c.call_ts, days)
        if c.symbol not in ret or k + lo < 0:
            continue
        rel = np.arange(lo, hi + 1)
        idx = k + rel
        valid = idx < len(days)
        ri = np.full(len(rel), np.nan)
        rm = np.full(len(rel), np.nan)
        ri[valid] = ret[c.symbol].to_numpy()[idx[valid]]
        rm[valid] = ret[config.MARKET].to_numpy()[idx[valid]]
        est = (rel >= config.EST_WINDOW[0]) & (rel <= config.EST_WINDOW[1])
        a, b = market_model(ri[est], rm[est])
        if np.isnan(b):
            continue
        ar = ri - (a + b * rm)
        win = lambda s, e: (rel >= s) & (rel <= e)
        row = {"symbol": c.symbol, "year": c.year, "quarter": c.quarter,
               "call_ts": c.call_ts, "day0": days[k] if k < len(days) else pd.NaT,
               "alpha": a, "beta": b}
        for name, (s, e) in config.CAR_WINDOWS.items():
            w = ar[win(s, e)]
            row[name] = w.sum() if not np.isnan(w).any() else np.nan     # needs every day in window
        row["pre_runup"] = np.nansum(ar[win(*config.PRE_RUNUP)])
        post, pre = ri[win(*config.VOL_POST)], ri[win(*config.VOL_PRE)]
        row["vol_change"] = np.log(np.std(post, ddof=1) / np.nanstd(pre, ddof=1)) \
            if not np.isnan(post).any() else np.nan
        pre_idx = idx[win(*config.VOL_PRE)]
        dv = close[c.symbol].to_numpy()[pre_idx] * vol[c.symbol].to_numpy()[pre_idx]
        row["log_dollar_vol"] = np.log(np.nanmean(dv))
        row["vix"] = close[config.VIX].to_numpy()[k - 1] if config.VIX in close else np.nan
        # fundamentals: latest fiscal quarter that ended before the call (within 110 days)
        f = fund[(fund["ticker"] == c.symbol) & (fund["period_end"] < c.call_ts)
                 & ((c.call_ts - fund["period_end"]).dt.days <= 110)]
        if len(f):
            f = f.sort_values("period_end").iloc[-1]
            p = unadjust_price(close[c.symbol].iloc[k - 2], days[k - 2], splits[splits["ticker"] == c.symbol])
            row["period_end"] = f["period_end"]
            row["sue"] = (f["eps"] - f["eps_prior"]) / p
            # Q4 EPS = FY (10-K) - 9 months (Q3 10-Q). A split between those two filings
            # mixes pre- and post-split EPS, so the SUE is set to missing in that case.
            s = splits[(splits["ticker"] == c.symbol)
                       & (splits["date"] > f["period_end"] - pd.Timedelta(days=100))
                       & (splits["date"] <= f["filed"])]
            if f["form"] == "10-K" and len(s):
                row["sue"] = np.nan
            row["rev_growth"] = f["rev"] / f["rev_prior"] - 1 if f["rev_prior"] else np.nan
        rows.append(row)
        keep = win(*config.PLOT_WINDOW)
        ar_rows.append(pd.DataFrame({"symbol": c.symbol, "year": c.year, "quarter": c.quarter,
                                     "rel_day": rel[keep], "ar": ar[keep]}))
    return pd.DataFrame(rows), pd.concat(ar_rows, ignore_index=True)


def main():
    calls = pd.read_parquet(config.PROCESSED / "sections.parquet")
    calls["call_ts"] = pd.to_datetime(calls["date"])
    calls = calls[["symbol", "year", "quarter", "call_ts", "n_words_prep", "n_words_qa"]]
    ret, close, vol, days = load_returns()
    splits = pd.read_parquet(config.RAW / "splits.parquet")
    fund = pd.read_parquet(config.RAW / "fundamentals.parquet")
    events, ar = build_events(calls, ret, close, vol, days, splits, fund)

    panel = events.merge(calls.drop(columns="call_ts"), on=["symbol", "year", "quarter"], how="left")
    for name in ["sentiment_lm", "sentiment_finbert", "sentiment_llm"]:
        path = config.PROCESSED / f"{name}.parquet"
        if path.exists():
            panel = panel.merge(pd.read_parquet(path), on=["symbol", "year", "quarter"], how="left")
    panel["sector"] = panel["symbol"].map(config.TICKERS)
    panel = panel.sort_values("call_ts").reset_index(drop=True)
    panel.to_parquet(config.PROCESSED / "panel.parquet", index=False)
    ar.to_parquet(config.PROCESSED / "event_ar.parquet", index=False)

    print(f"Panel: {len(panel)} calls, {panel['symbol'].nunique()} firms, "
          f"{panel['call_ts'].min().date()} to {panel['call_ts'].max().date()}")
    print("Missing share by variable:")
    cols = list(config.CAR_WINDOWS) + ["vol_change"] + config.FIN_CONTROLS + config.LM_VARS + config.AI_VARS
    print(panel[[c for c in cols if c in panel]].isna().mean().round(3).to_string())


if __name__ == "__main__":
    main()
