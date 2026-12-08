"""Split a transcript into management's prepared remarks and the Q&A session."""
import json
import re

import pandas as pd

from src import config

QA_WORD = re.compile(r"\bquestions?\b|\bq\s*&\s*a\b", re.I)
OPERATOR = re.compile(r"\boperator\b", re.I)    # "Operator", "Conference Operator", ...
MIN_PREP_WORDS = 300     # management must have spoken this much before Q&A can start


def split_sections(turns):
    """turns: list of {"speaker", "text"}. Returns (prepared_text, qa_text).

    Q&A starts at the first Operator turn that mentions questions AFTER management
    has spoken at least MIN_PREP_WORDS words. The word threshold stops the operator's
    opening line ("...there will be a question-and-answer session") or a list of
    participants at the top of the transcript from starting the Q&A too early.
    If no such turn exists but the operator does open questions early, the call is
    treated as Q&A-only (e.g. Walmart posts pre-recorded remarks and the live call is
    only Q&A). With no operator question turn at all, everything is prepared remarks.
    Operator turns themselves are dropped.
    """
    is_op = [bool(OPERATOR.search(t.get("speaker") or "")) for t in turns]
    words_before, total = [], 0
    for t, op in zip(turns, is_op):
        words_before.append(total)
        if not op:
            total += len((t.get("text") or "").split())
    cands = [i for i, (t, op) in enumerate(zip(turns, is_op)) if op and QA_WORD.search(t.get("text") or "")]
    late = [i for i in cands if words_before[i] >= MIN_PREP_WORDS]
    if late:
        qa_at = late[0]
    elif cands:
        qa_at = 0                      # Q&A-only call
    else:
        qa_at = None
    keep = lambda ts: " ".join(t.get("text") or "" for t in ts
                               if not OPERATOR.search(t.get("speaker") or "")).strip()
    if qa_at is None:
        return keep(turns), ""
    return keep(turns[:qa_at]), keep(turns[qa_at:])


def sentences(text):
    """Simple regex sentence splitter (no downloads needed). Drops very short fragments."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", text or "")
    return [p.strip() for p in parts if len(p.split()) >= 6]


def main():
    df = pd.read_parquet(config.RAW / "transcripts.parquet")
    prep, qa = [], []
    for s in df["structured_content"]:
        turns = json.loads(s) if s else []
        p, q = split_sections(turns)
        prep.append(p)
        qa.append(q)
    df["prepared"] = prep
    df["qa"] = qa
    # no speaker structure at all: use the raw text as prepared remarks
    empty = (df["prepared"].str.len() == 0) & (df["qa"].str.len() == 0)
    df.loc[empty, "prepared"] = df.loc[empty, "content"]
    df["n_words_prep"] = df["prepared"].str.split().str.len()
    df["n_words_qa"] = df["qa"].str.split().str.len()
    keys = ["symbol", "year", "quarter"]
    out = df[keys + ["date", "prepared", "qa", "n_words_prep", "n_words_qa"]]

    # if sections changed since the last run, drop those calls from the FinBERT cache
    # so only they get rescored (instead of rescoring every call)
    old_path = config.PROCESSED / "sections.parquet"
    cache = config.PROCESSED / "finbert_cache.parquet"
    if old_path.exists() and cache.exists():
        old = pd.read_parquet(old_path)
        m = out.merge(old, on=keys, how="left", suffixes=("", "_old"))
        changed = m[(m["prepared"] != m["prepared_old"]) | (m["qa"] != m["qa_old"])][keys]
        c = pd.read_parquet(cache)
        c = c.merge(changed.assign(_drop=1), on=keys, how="left")
        c[c["_drop"].isna()].drop(columns="_drop").to_parquet(cache, index=False)
        print(f"{len(changed)} calls changed since last run - they will be rescored by FinBERT")

    out.to_parquet(old_path, index=False)
    print(f"Split {len(out)} calls. With Q&A: {(out['n_words_qa'] > 0).mean():.0%}. "
          f"Q&A-only: {(out['n_words_prep'] == 0).sum()}. "
          f"Under {MIN_PREP_WORDS} prepared words: {((out['n_words_prep'] > 0) & (out['n_words_prep'] < MIN_PREP_WORDS)).sum()}")
    print(out[["n_words_prep", "n_words_qa"]].describe().round(0).to_string())


if __name__ == "__main__":
    main()
