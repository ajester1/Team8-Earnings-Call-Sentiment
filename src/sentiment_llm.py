"""Step 2c (optional). LLM sentiment and uncertainty scores.

Sends each section (in chunks of LLM_MAX_WORDS words) to an LLM with a fixed
prompt at temperature 0 and asks for JSON scores. Chunk scores are averaged,
weighted by chunk length. Raw responses are cached in data/processed/llm_cache.jsonl
so the run is resumable and every score can be audited.

Needs OPENAI_API_KEY (LLM_PROVIDER=openai) or ANTHROPIC_API_KEY (LLM_PROVIDER=anthropic).
If no key is set this step is skipped and the models use FinBERT only.
Cost guide: ~450 calls x ~10k words is roughly 6M input tokens.
"""
import json
import os
import re

import pandas as pd

from src import config

CACHE = config.PROCESSED / "llm_cache.jsonl"

PROMPT = """You are a financial analyst reading part of a company's quarterly earnings call.
Rate ONLY the language of company management in the excerpt below. Do not use any outside
knowledge of the company, its stock price, or events after the call.

Return JSON with exactly these keys:
  "tone": number from -1 (very negative about business outlook and results) to 1 (very positive)
  "uncertainty": number from 0 (management is clear and confident) to 1 (very uncertain, hedged, vague about the future)
  "reason": one short sentence

Excerpt:
\"\"\"{text}\"\"\""""


def chunks(text, n):
    w = (text or "").split()
    return [" ".join(w[i:i + n]) for i in range(0, len(w), n)]


def ask(text):
    prompt = PROMPT.format(text=text)
    if config.LLM_PROVIDER == "anthropic":
        import anthropic
        msg = anthropic.Anthropic().messages.create(
            model=config.LLM_MODEL, max_tokens=200, temperature=0,
            messages=[{"role": "user", "content": prompt}])
        raw = msg.content[0].text
    else:
        from openai import OpenAI
        resp = OpenAI().chat.completions.create(
            model=config.LLM_MODEL, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}])
        raw = resp.choices[0].message.content
    m = re.search(r"\{.*\}", raw, re.S)
    d = json.loads(m.group(0))
    tone = min(1.0, max(-1.0, float(d["tone"])))           # clamp out-of-range answers
    unc = min(1.0, max(0.0, float(d["uncertainty"])))
    return tone, unc, raw


def section_score(key, text, cache, fh):
    parts = chunks(text, config.LLM_MAX_WORDS)
    if not parts:
        return float("nan"), float("nan")
    tones, uncs, wts = [], [], []
    for i, part in enumerate(parts):
        k = f"{key}|{i}|{config.LLM_MODEL}"
        if k not in cache:
            tone, unc, raw = ask(part)
            cache[k] = {"key": k, "tone": tone, "unc": unc, "raw": raw}
            fh.write(json.dumps(cache[k]) + "\n")
            fh.flush()
        tones.append(cache[k]["tone"])
        uncs.append(cache[k]["unc"])
        wts.append(len(part.split()))
    s = sum(wts)
    return sum(t * w for t, w in zip(tones, wts)) / s, sum(u * w for u, w in zip(uncs, wts)) / s


def main():
    key_name = "ANTHROPIC_API_KEY" if config.LLM_PROVIDER == "anthropic" else "OPENAI_API_KEY"
    if not os.environ.get(key_name):
        print(f"{key_name} not set - skipping LLM scoring (models will use FinBERT only).")
        return
    df = pd.read_parquet(config.PROCESSED / "sections.parquet")
    cache = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            d = json.loads(line)
            cache[d["key"]] = d
    rows = []
    with open(CACHE, "a") as fh:
        for n, r in enumerate(df.itertuples(), 1):
            base = f"{r.symbol}|{r.year}|{r.quarter}"
            tp, up = section_score(base + "|prep", r.prepared, cache, fh)
            tq, uq = section_score(base + "|qa", r.qa, cache, fh)
            rows.append({"symbol": r.symbol, "year": r.year, "quarter": r.quarter,
                         "llm_tone_prep": tp, "llm_unc_prep": up, "llm_tone_qa": tq, "llm_unc_qa": uq})
            if n % 25 == 0:
                print(f"  {n}/{len(df)} calls scored")
    out = pd.DataFrame(rows)
    out.to_parquet(config.PROCESSED / "sentiment_llm.parquet", index=False)
    print(out.describe().round(3).to_string())


if __name__ == "__main__":
    main()
