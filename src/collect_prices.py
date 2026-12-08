"""Step 1b. Download daily prices from Yahoo Finance.

Saves data/raw/prices.parquet in long format with columns
date, ticker, adj_close (total-return price), close (split-adjusted only), volume.
Also saves data/raw/splits.parquet (used to undo split adjustment when scaling EPS).
"""
import pandas as pd
import yfinance as yf

from src import config


def download_one(ticker):
    df = yf.download(ticker, start=config.PRICE_START, end=config.PRICE_END,
                     auto_adjust=False, progress=False)
    if df.empty:
        raise ValueError(f"No price data returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):        # yfinance returns (field, ticker) columns
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns={"Adj Close": "adj_close", "Close": "close", "Volume": "volume"})
    df = df[["adj_close", "close", "volume"]].reset_index().rename(columns={"Date": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df["ticker"] = ticker
    return df


def main():
    tickers = list(config.TICKERS) + [config.MARKET, config.VIX]
    frames, splits = [], []
    for t in tickers:
        print(f"  downloading {t}")
        frames.append(download_one(t))
        if t in config.TICKERS:
            s = yf.Ticker(t).splits
            if len(s):
                s = s.reset_index()
                s.columns = ["date", "ratio"]
                s["date"] = pd.to_datetime(s["date"]).dt.tz_localize(None).dt.normalize()
                s["ticker"] = t
                splits.append(s)
    prices = pd.concat(frames, ignore_index=True)
    prices.to_parquet(config.RAW / "prices.parquet", index=False)
    split_df = pd.concat(splits, ignore_index=True) if splits else \
        pd.DataFrame(columns=["date", "ratio", "ticker"])
    split_df.to_parquet(config.RAW / "splits.parquet", index=False)
    print(f"Saved {len(prices):,} price rows, {prices['date'].min().date()} to {prices['date'].max().date()}")
    print(f"Splits found: {len(split_df)}")


if __name__ == "__main__":
    main()
