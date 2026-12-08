# Methodology details

## 1. Sample construction
- **Firms:** the 15 firms in `src/config.py`, chosen to span 8 sectors, all with continuous call coverage.
- **Calls:** fiscal quarters of calendar years 2018-2025 from the Hugging Face transcript dataset. 2025 is partial because the dataset ends in mid-2025. Duplicate (symbol, year, quarter) rows are dropped.
- **Prepared remarks vs Q&A:** the Q&A section starts at the first Operator turn, after management has spoken, that announces questions (regex in `text_utils.py`). Operator text is removed. If no Q&A marker is found, the whole call counts as prepared remarks, and the share of calls with a detected Q&A is printed when the step runs.

## 2. Sentiment measures
| Variable | Definition |
|---|---|
| `lm_tone_prep`, `lm_tone_qa` | (LM positive − LM negative) / (positive + negative) words |
| `lm_unc_prep`, `lm_unc_qa` | LM uncertainty words as % of all words |
| `fb_tone_prep`, `fb_tone_qa` | Mean over sentences of FinBERT P(positive) − P(negative). Up to 100 sentences per section, sampled with a fixed seed |
| `llm_*` (optional) | LLM tone (−1 to 1) and uncertainty (0 to 1), temperature 0, fixed prompt in `sentiment_llm.py`, averaged over 5,000-word chunks |

The LM dictionary was built for 10-K filings, not spoken calls. Words such as "question" or
"challenge" can be misclassified in a conversational context, and this is one motivation for FinBERT.

## 3. Event timing and abnormal returns
- Call timestamps are treated as U.S. Eastern time. A call at or after 16:00 is assigned to the next trading day (day 0). Otherwise day 0 is the call date, or the next trading day if the market is closed.
- The market model is r_i = α + β·r_SPY + ε, estimated on days [−250, −30] with at least 100 observations.
- Outcomes:
  - CAR[0,+1], the announcement reaction. The two-day window absorbs any error in call timing.
  - CAR[0,+4], the five-day reaction.
  - CAR[+2,+21], the post-call drift. It starts after the reaction, so a trader could enter it.
  - vol_change = log(std of returns on days [+2,+21] / std on days [−60,−11]).

## 4. Financial controls
| Variable | Definition | Timing |
|---|---|---|
| `sue` | (EPS_q − EPS_{q−4}) / price on day −2, from a seasonal random walk. Both EPS values come from the same SEC filing, so splits and restatements do not distort the change. The price is un-adjusted for later splits. | Released with the call |
| `rev_growth` | Revenue_q / Revenue_{q−4} − 1, from the same filing | Released with the call |
| `log_dollar_vol` | log of mean(close × volume) over days [−60, −11]. This proxies size and liquidity, and the product is unaffected by split adjustment. | Before the call |
| `pre_runup` | CAR[−20, −2] | Before the call |
| `vix` | VIX close on day −1 | Before the call |

Q4 values are derived as full year (10-K) minus nine months (Q3 10-Q). If a stock split falls between
those two filings, the Q4 SUE is set to missing (see `tests/test_pipeline.py`).

## 5. Models and inference
- **In sample:** OLS on a common sample. Regressors are winsorized at 1/99% and standardized, so each coefficient is the effect of a one-standard-deviation change on the outcome. Standard errors are HC1. A robustness column adds firm fixed effects with firm-clustered SEs, which should be read with care because there are only 15 clusters. A Wald test checks whether the sentiment block is jointly zero.
- **Event study:** terciles of each tone measure are formed within each calendar year, and High − Low is tested with Welch's t-test.
- **Out of sample:** expanding window by year, starting with test year 2021. Winsorization cut-offs and z-scores are estimated on the training years only. OOS R² = 1 − SSE_model / SSE_hist.mean. The Clark-West (2007) MSPE-adjusted statistic is used for nested comparisons against M1.
- **Trading rule:** sign of the forecast drift → long or short the stock's abnormal return from day +2 to day +21, minus 10 bp per round trip. A pure tone rule (FinBERT Q&A tone above the training median) and an always-long benchmark are included for comparison.

## 6. Look-ahead and leakage safeguards
1. Day 0 is defined by the call timestamp, and the tradable window starts at day +2.
2. Controls use only data dated before day 0, except earnings and revenue, which are released with the call itself.
3. Out-of-sample scaling and winsorization use training data only, and `tests/test_pipeline.py::test_fit_transform_uses_training_stats_only` checks this.
4. Train and test splits are by calendar time, never random.
5. The LLM prompt forbids outside knowledge, although an LLM trained after the call may still "know" what happened next. This is a limitation and is discussed in the report.
