"""Run the whole pipeline in order.

    python run_all.py                 # real data (needs internet; ~30-60 min first time)
    python run_all.py --skip-download # reuse data/raw files already downloaded
    python run_all.py --demo          # synthetic data, no internet, ~1 min (pipeline test)
"""
import os
import subprocess
import sys

DEMO = "--demo" in sys.argv
SKIP = "--skip-download" in sys.argv or DEMO

steps = []
if DEMO:
    steps.append(["src.make_demo_data"])
elif not SKIP:
    steps += [["src.collect_transcripts"], ["src.collect_prices"], ["src.collect_fundamentals"]]
steps += [
    ["src.text_utils"],                                         # split prepared remarks / Q&A
    ["src.sentiment_lm"],                                       # Loughran-McDonald dictionary
    ["src.sentiment_finbert"] + (["--demo"] if DEMO else []),   # FinBERT
]
if not DEMO:
    steps.append(["src.sentiment_llm"])                          # optional, skipped without API key
steps += [["src.build_panel"], ["src.regressions"], ["src.event_study"], ["src.oos_forecast"]]

env = dict(os.environ, PROJECT_DEMO="1" if DEMO else "0")
for s in steps:
    print(f"\n=== python -m {' '.join(s)} ===", flush=True)
    r = subprocess.run([sys.executable, "-m"] + s, env=env)
    if r.returncode != 0:
        sys.exit(f"Step {s[0]} failed - fix it and rerun (finished steps are saved).")
print("\nDone. Tables in outputs/tables, figures in outputs/figures" + (" (demo: outputs/demo/)" if DEMO else ""))
