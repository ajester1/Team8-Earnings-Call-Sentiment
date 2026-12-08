"""Step 1c. Quarterly EPS and revenue from SEC EDGAR (XBRL company facts API).

For every quarter we take the current-quarter value AND the prior-year
same-quarter value from the SAME filing. Using one filing for both makes the
year-over-year change immune to stock splits (the prior-year EPS is restated
in that filing) and to later restatements.

Q4 is not reported as a 3-month number in most 10-Ks, so
  Q4 = full year (10-K) - first nine months (Q3 10-Q),
done separately for the current and the prior year.

Output: data/raw/fundamentals.parquet with
ticker, period_end, filed, form, eps, eps_prior, rev, rev_prior
"""
import time

import pandas as pd
import requests

from src import config

EPS_TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasic"]
REV_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "RevenuesNetOfInterestExpense",                      # banks (e.g. BAC)
    "SalesRevenueNet",                                   # pre-2018 tag
    "RevenueFromContractWithCustomerIncludingAssessedTax",
]


def sec_get(url):
    r = requests.get(url, headers={"User-Agent": config.SEC_USER_AGENT}, timeout=30)
    r.raise_for_status()
    time.sleep(0.15)                                     # SEC limit: 10 requests/second
    return r.json()


def facts_frame(facts, tags, unit):
    """Stack the duration facts for the given tags into one DataFrame."""
    out = []
    for priority, tag in enumerate(tags):
        node = facts.get("us-gaap", {}).get(tag)
        if not node or unit not in node["units"]:
            continue
        d = pd.DataFrame(node["units"][unit])
        if "start" not in d:
            continue
        d["tag_priority"] = priority
        out.append(d)
    if not out:
        return pd.DataFrame()
    d = pd.concat(out, ignore_index=True)
    d = d[d["form"].isin(["10-Q", "10-K"])].copy()
    d["start"] = pd.to_datetime(d["start"])
    d["end"] = pd.to_datetime(d["end"])
    d["filed"] = pd.to_datetime(d["filed"])
    d["days"] = (d["end"] - d["start"]).dt.days
    return d


def pick(d, lo, hi, end, tol=7):
    """Value with duration in [lo, hi] days ending within tol days of `end` (best tag first)."""
    m = d[(d["days"].between(lo, hi)) & ((d["end"] - end).abs().dt.days <= tol)]
    if m.empty:
        return None
    return m.sort_values("tag_priority").iloc[0]["val"]


def quarterly_pairs(d):
    """Return one row per filing: current-quarter value and prior-year value."""
    if d.empty:
        return pd.DataFrame(columns=["period_end", "filed", "form", "cur", "prior"])
    rows = []
    for accn, g in d.groupby("accn"):
        form = g["form"].iloc[0]
        filed = g["filed"].max()
        if form == "10-Q":
            q = g[g["days"].between(80, 100)]
            if q.empty:
                continue
            end = q["end"].max()
            cur = pick(g, 80, 100, end)
            prior = pick(g, 80, 100, end - pd.DateOffset(years=1))
        else:  # 10-K
            fy = g[g["days"].between(350, 380)]
            if fy.empty:
                continue
            end = fy["end"].max()
            cur = pick(g, 80, 100, end)                  # some firms do report Q4 directly
            prior = pick(g, 80, 100, end - pd.DateOffset(years=1))
            if cur is None or prior is None:
                fy_cur = pick(g, 350, 380, end)
                fy_prior = pick(g, 350, 380, end - pd.DateOffset(years=1))
                start = fy[fy["end"] == end]["start"].iloc[0]
                # the Q3 10-Q of the same fiscal year: 9-month period starting at the FY start
                nine = d[(d["form"] == "10-Q") & d["days"].between(260, 290)
                         & ((d["start"] - start).abs().dt.days <= 7)]
                if nine.empty or fy_cur is None or fy_prior is None:
                    continue
                q3 = d[d["accn"] == nine.sort_values("filed")["accn"].iloc[0]]
                nine_end = nine["end"].max()
                n_cur = pick(q3, 260, 290, nine_end)
                n_prior = pick(q3, 260, 290, nine_end - pd.DateOffset(years=1))
                if n_cur is None or n_prior is None:
                    continue
                cur, prior = fy_cur - n_cur, fy_prior - n_prior
        rows.append({"period_end": end, "filed": filed, "form": form, "cur": cur, "prior": prior})
    out = pd.DataFrame(rows)
    # if a period appears in several filings keep the original (earliest) one
    return out.sort_values("filed").drop_duplicates("period_end", keep="first")


def one_ticker(ticker, cik):
    facts = sec_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")["facts"]
    eps = quarterly_pairs(facts_frame(facts, EPS_TAGS, "USD/shares"))
    rev = quarterly_pairs(facts_frame(facts, REV_TAGS, "USD"))
    eps = eps.rename(columns={"cur": "eps", "prior": "eps_prior"})
    rev = rev.rename(columns={"cur": "rev", "prior": "rev_prior"})[["period_end", "rev", "rev_prior"]]
    out = eps.merge(rev, on="period_end", how="outer")
    out["ticker"] = ticker
    return out


def main():
    lookup = sec_get("https://www.sec.gov/files/company_tickers.json")
    cik = {v["ticker"]: int(v["cik_str"]) for v in lookup.values()}
    frames = []
    for t in config.TICKERS:
        print(f"  EDGAR {t}")
        frames.append(one_ticker(t, cik[t]))
    df = pd.concat(frames, ignore_index=True).sort_values(["ticker", "period_end"])
    df = df[df["period_end"] >= "2016-01-01"]
    df.to_parquet(config.RAW / "fundamentals.parquet", index=False)
    cov = df.groupby("ticker")[["eps", "eps_prior", "rev", "rev_prior"]].apply(lambda g: g.notna().mean())
    print(f"Saved {len(df)} firm-quarters. Share of non-missing values:\n{cov.round(2).to_string()}")


if __name__ == "__main__":
    main()
