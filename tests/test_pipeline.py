"""Unit tests: run with  python -m pytest -q  from the repo root."""
import subprocess
import sys

import numpy as np
import pandas as pd

from src import build_panel, config
from src.model_utils import fit_transform
from src.oos_forecast import clark_west
from src.sentiment_lm import load_lm, score
from src.text_utils import sentences, split_sections


def test_lm_counts_known_words():
    lm = load_lm()
    s = score("Profit growth was strong but losses and uncertain demand may continue.", lm)
    assert s["pos"] >= 1 and s["neg"] >= 1          # STRONG / LOSSES
    assert s["unc"] > 0                              # UNCERTAIN, MAY
    assert -1 <= s["tone"] <= 1


def test_lm_empty_text_is_nan():
    assert np.isnan(score("", load_lm())["tone"])


LONG = " ".join(["Revenue grew and margins expanded in every segment this quarter."] * 40)   # 400 words


def test_split_sections_finds_qa_and_drops_operator():
    turns = [{"speaker": "Operator", "text": "Welcome. After the remarks there will be a question-and-answer session."},
             {"speaker": "CEO", "text": LONG},
             {"speaker": "Operator", "text": "We will now begin the question-and-answer session."},
             {"speaker": "Analyst", "text": "A question."},
             {"speaker": "CFO", "text": "An answer."}]
    prep, qa = split_sections(turns)
    assert prep == LONG
    assert "A question." in qa and "An answer." in qa and "Welcome" not in prep + qa


def test_split_sections_ignores_participant_list_and_early_operator_mention():
    """Real bug from the first run (AMZN, NVDA, JNJ): a participant list at the top was
    treated as management speech, so the operator's opening line started the Q&A."""
    turns = [{"speaker": "Participants", "text": "Jane Doe - CFO John Roe - CEO Ann Lee - Big Bank"},
             {"speaker": "Operator", "text": "Welcome. A question-and-answer session will follow the prepared remarks."},
             {"speaker": "CFO", "text": LONG},
             {"speaker": "Operator", "text": "Our first question comes from Ann Lee."},
             {"speaker": "Ann Lee", "text": "How is demand?"}]
    prep, qa = split_sections(turns)
    assert LONG in prep and "How is demand?" in qa and LONG not in qa


def test_split_sections_qa_only_call():
    """Walmart-style call: remarks are pre-recorded, the live call is only Q&A."""
    turns = [{"speaker": "Operator", "text": "Our first question comes from an analyst."},
             {"speaker": "Analyst", "text": "Question about margins?"},
             {"speaker": "CEO", "text": "Margins were fine."}]
    prep, qa = split_sections(turns)
    assert prep == "" and "Margins were fine." in qa


def test_split_sections_other_operator_wording():
    turns = [{"speaker": "CEO", "text": LONG},
             {"speaker": "Conference Operator", "text": "We will now open the line for questions."},
             {"speaker": "Analyst", "text": "Thanks."}]
    prep, qa = split_sections(turns)
    assert prep == LONG and qa == "Thanks."


def test_split_sections_without_qa():
    prep, qa = split_sections([{"speaker": "CEO", "text": "Only remarks."}])
    assert prep == "Only remarks." and qa == ""


def test_sentence_splitter_drops_fragments():
    s = sentences("Revenue grew ten percent this year. Thanks. Margins expanded by two full points.")
    assert len(s) == 2


def test_event_day_after_close_moves_to_next_trading_day():
    days = pd.DatetimeIndex(pd.bdate_range("2024-01-01", "2024-01-31"))
    tue = pd.Timestamp("2024-01-09")
    assert days[build_panel.event_day(tue + pd.Timedelta(hours=8, minutes=30), days)] == tue
    assert days[build_panel.event_day(tue + pd.Timedelta(hours=17), days)] == pd.Timestamp("2024-01-10")
    sat = pd.Timestamp("2024-01-13 10:00")                         # weekend call -> Monday
    assert days[build_panel.event_day(sat, days)] == pd.Timestamp("2024-01-15")


def test_market_model_recovers_alpha_beta():
    rng = np.random.default_rng(0)
    rm = rng.normal(0, 0.01, 500)
    ri = 0.001 + 1.3 * rm + rng.normal(0, 0.001, 500)
    a, b = build_panel.market_model(ri, rm)
    assert abs(b - 1.3) < 0.02 and abs(a - 0.001) < 0.0002


def test_unadjust_price_for_split():
    splits = pd.DataFrame({"date": [pd.Timestamp("2020-08-31")], "ratio": [4.0]})
    assert build_panel.unadjust_price(125.0, pd.Timestamp("2020-08-01"), splits) == 500.0
    assert build_panel.unadjust_price(125.0, pd.Timestamp("2020-09-15"), splits) == 125.0


def test_fit_transform_uses_training_stats_only():
    train = pd.DataFrame({"x": np.arange(100.0)})
    test = pd.DataFrame({"x": [1000.0]})                # extreme test value must not move the scaling
    tr, te = fit_transform(train, test, ["x"])
    assert abs(tr["x"].mean()) < 1e-9
    assert te["x"].iloc[0] == tr["x"].max()             # clipped at the TRAINING 99th percentile


def test_clark_west_detects_better_model():
    rng = np.random.default_rng(1)
    x = rng.normal(size=400)
    y = 0.5 * x + rng.normal(size=400)
    stat, p = clark_west(y, np.zeros(400), 0.5 * x)
    assert p < 0.01


def test_finbert_sampling_seed_is_reproducible_across_runs():
    """The sentence sample must be identical every time the pipeline runs."""
    code = ("from src import sentiment_finbert as f;"
            "print(f.call_seed('AAPL', 2020, 1))")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           cwd=config.ROOT).stdout for _ in range(3)}
    assert len(outs) == 1, outs


def test_edgar_q4_derivation_and_split_safe_yoy():
    """Fake SEC facts: FY2023 (Q1-Q3 10-Qs + 10-K) with a 2:1 split before the FY2023 10-K.
    Q4 must equal FY - 9M using values from consistent filings."""
    from src.collect_fundamentals import facts_frame, quarterly_pairs

    def f(start, end, val, accn, form, filed):
        return {"start": start, "end": end, "val": val, "accn": accn, "form": form, "filed": filed}
    rows = [
        # Q3 2023 10-Q: 3-month and 9-month, current and prior year (pre-split numbers)
        f("2023-07-01", "2023-09-30", 2.0, "q3", "10-Q", "2023-11-01"),
        f("2022-07-01", "2022-09-30", 1.5, "q3", "10-Q", "2023-11-01"),
        f("2023-01-01", "2023-09-30", 6.0, "q3", "10-Q", "2023-11-01"),
        f("2022-01-01", "2022-09-30", 4.5, "q3", "10-Q", "2023-11-01"),
        # FY2023 10-K filed after a 2:1 split: annual values restated (halved)
        f("2023-01-01", "2023-12-31", 4.0, "k", "10-K", "2024-02-15"),
        f("2022-01-01", "2022-12-31", 3.0, "k", "10-K", "2024-02-15"),
    ]
    facts = {"us-gaap": {"EarningsPerShareDiluted": {"units": {"USD/shares": rows}}}}
    out = quarterly_pairs(facts_frame(facts, ["EarningsPerShareDiluted"], "USD/shares")).set_index("period_end")
    q3 = out.loc[pd.Timestamp("2023-09-30")]
    assert (q3["cur"], q3["prior"]) == (2.0, 1.5)
    q4 = out.loc[pd.Timestamp("2023-12-31")]
    # Q4 = FY - 9M. Here the 9M values are pre-split and FY is post-split, so the result is
    # nonsense (-2.0). build_panel sets SUE to missing for 10-K quarters with a split in between.
    assert (q4["cur"], q4["prior"]) == (4.0 - 6.0, 3.0 - 4.5)
