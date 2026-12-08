"""Diagnostic used during the project (see documentation/ai_workflow.md, case D4).

Lists calls whose prepared-remarks section is suspiciously short or that have no Q&A,
and prints the first speaker turns of the worst case. Read-only: changes no files.
Run:  python check_sections.py
"""
import json

import pandas as pd

d = pd.read_parquet("data/processed/sections.parquet")
short = d[d.n_words_prep < 400].sort_values("n_words_prep")
print(len(short), "calls with under 400 words of prepared remarks")
print(short.groupby("symbol").size().to_string())
print()
for r in short.head(6).itertuples():
    print(r.symbol, r.year, r.quarter, "| prep words:", r.n_words_prep, "| QA words:", r.n_words_qa)
    print("   prepared starts:", r.prepared[:200].replace("\n", " "))
print()
noqa = d[d.n_words_qa == 0]
print(len(noqa), "calls with no Q&A detected")
print(noqa.groupby("symbol").size().to_string())

if len(short):
    t = pd.read_parquet("data/raw/transcripts.parquet")
    r = short.iloc[0]
    row = t[(t.symbol == r.symbol) & (t.year == r.year) & (t.quarter == r.quarter)].iloc[0]
    print()
    print("First 5 speaker turns of", r.symbol, r.year, r.quarter)
    for turn in json.loads(row.structured_content)[:5]:
        print(" -", turn.get("speaker"), ":", (turn.get("text") or "")[:150].replace("\n", " "))
