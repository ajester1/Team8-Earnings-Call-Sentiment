"""Step 2b. AI sentiment with FinBERT (ProsusAI/finbert), a BERT model fine-tuned on financial text.

Each sentence gets probabilities (positive, negative, neutral).
Section tone = mean over sentences of P(positive) - P(negative), in [-1, 1].

Runs on a laptop CPU. To keep run time reasonable, FINBERT_MAX_SENT sentences
are sampled per section (fixed seed, so results are reproducible). Results are
cached per call, so an interrupted run picks up where it stopped.

Usage:  python -m src.sentiment_finbert            (real model)
        python -m src.sentiment_finbert --demo     (no download; LM-based stand-in for testing)
"""
import random
import sys
import zlib

import pandas as pd

from src import config
from src.text_utils import sentences

CACHE = config.PROCESSED / "finbert_cache.parquet"


class FinBert:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(config.FINBERT_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(config.FINBERT_MODEL).eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.i_pos, self.i_neg = labels["positive"], labels["negative"]

    def tone(self, sents):
        if not sents:
            return float("nan")
        vals = []
        for i in range(0, len(sents), 32):
            batch = self.tok(sents[i:i + 32], padding=True, truncation=True, max_length=96, return_tensors="pt")
            with self.torch.no_grad():
                p = self.torch.softmax(self.model(**batch).logits, dim=-1)
            vals += (p[:, self.i_pos] - p[:, self.i_neg]).tolist()
        return sum(vals) / len(vals)


class DemoScorer:
    """Stand-in used only for pipeline testing: sentence-level LM tone."""
    def __init__(self):
        from src.sentiment_lm import load_lm, score
        self.lm, self.score = load_lm(), score

    def tone(self, sents):
        if not sents:
            return float("nan")
        return sum(self.score(s, self.lm)["tone"] for s in sents) / len(sents)


def call_seed(symbol, year, quarter):
    # zlib.crc32 is stable across runs; Python's built-in hash() of a string is not
    return zlib.crc32(f"{symbol}|{year}|{quarter}|{config.SEED}".encode())


def sample(sents, k, seed):
    if k is None or len(sents) <= k:
        return sents
    return random.Random(seed).sample(sents, k)


def main(demo=False):
    df = pd.read_parquet(config.PROCESSED / "sections.parquet")
    scorer = DemoScorer() if demo else FinBert()
    cache = pd.read_parquet(CACHE) if (CACHE.exists() and not demo) else pd.DataFrame()
    done = set(zip(cache["symbol"], cache["year"], cache["quarter"])) if len(cache) else set()
    rows = cache.to_dict("records") if len(cache) else []
    todo = [r for r in df.itertuples() if (r.symbol, r.year, r.quarter) not in done]
    print(f"FinBERT: {len(done)} cached, {len(todo)} to score")
    for n, r in enumerate(todo, 1):
        seed = call_seed(r.symbol, r.year, r.quarter)
        rows.append({"symbol": r.symbol, "year": r.year, "quarter": r.quarter,
                     "fb_tone_prep": scorer.tone(sample(sentences(r.prepared), config.FINBERT_MAX_SENT, seed)),
                     "fb_tone_qa": scorer.tone(sample(sentences(r.qa), config.FINBERT_MAX_SENT, seed + 1))})
        if n % 20 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)} done")
            if not demo:
                pd.DataFrame(rows).to_parquet(CACHE, index=False)
    out = pd.DataFrame(rows)
    out.to_parquet(config.PROCESSED / "sentiment_finbert.parquet", index=False)
    print(out[["fb_tone_prep", "fb_tone_qa"]].describe().round(3).to_string())


if __name__ == "__main__":
    main(demo="--demo" in sys.argv)
