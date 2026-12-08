"""Step 1a. Download earnings-call transcripts for the sample firms.

Source: Hugging Face dataset kurry/sp500_earnings_transcripts (public).
Streams the dataset so the full ~2 GB file never has to sit on disk,
keeps only our tickers and years, and saves data/raw/transcripts.parquet.
"""
import json

import pandas as pd

from src import config


def main():
    from datasets import load_dataset  # imported here so other steps don't need it

    wanted = set(config.TICKERS)
    ds = load_dataset(config.HF_DATASET, split="train", streaming=True)
    rows = []
    for i, rec in enumerate(ds):
        if i % 2000 == 0:
            print(f"  scanned {i:,} transcripts, kept {len(rows)}")
        if rec["symbol"] not in wanted:
            continue
        if not (config.START_YEAR <= int(rec["year"]) <= config.END_YEAR):
            continue
        rows.append({
            "symbol": rec["symbol"],
            "year": int(rec["year"]),
            "quarter": int(rec["quarter"]),
            "date": rec["date"],
            "content": rec["content"] or "",
            # keep speaker turns as JSON text so parquet stores it simply
            "structured_content": json.dumps(rec.get("structured_content") or []),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No transcripts matched. Check config.TICKERS and the dataset name.")
    df = df.drop_duplicates(["symbol", "year", "quarter"]).sort_values(["symbol", "date"])
    missing = wanted - set(df["symbol"])
    if missing:
        print(f"WARNING: no transcripts found for {sorted(missing)}")
    df.to_parquet(config.RAW / "transcripts.parquet", index=False)
    print(f"Saved {len(df)} transcripts for {df['symbol'].nunique()} firms")
    print(df.groupby("symbol").size().to_string())


if __name__ == "__main__":
    main()
