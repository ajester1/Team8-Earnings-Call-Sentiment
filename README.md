# Team8-Earnings-Call-Sentiment

BMGT347 final project on earnings-call sentiment and post-call stock returns.

## Can AI Predict Stock Performance Through Earnings-Call Sentiment?

BMGT347 Quantitative Financial Analysis, final project (Fall 2026)

**Team 8:** Abby Jester (team lead), Jake Cotoia, Ines De Remedios, Amari Mehta, Sara Shibu

## Research question
Does the language executives use on quarterly earnings calls (positive tone, negative tone and
uncertainty) help explain or predict a stock's subsequent abnormal returns and volatility, beyond
standard financial information? Does AI-based sentiment (FinBERT, optionally an LLM) add value
over a traditional finance dictionary (Loughran-McDonald)?

## Data
| Source | What | Script |
|---|---|---|
| Hugging Face `kurry/sp500_earnings_transcripts` | Earnings-call transcripts with speaker turns, 2018-2025 | `src/collect_transcripts.py` |
| Yahoo Finance (`yfinance`) | Daily prices, volume and splits for 15 firms, SPY and VIX | `src/collect_prices.py` |
| SEC EDGAR XBRL company facts | Quarterly diluted EPS and revenue (current and prior year, same filing) | `src/collect_fundamentals.py` |
| Loughran-McDonald master dictionary (bundled in `pysentiment2`) | Positive, negative and uncertainty word lists | `src/sentiment_lm.py` |
| FinBERT (`ProsusAI/finbert`) | Sentence-level financial sentiment | `src/sentiment_finbert.py` |

**Sample:** 15 large U.S. firms in 8 sectors (AAPL, MSFT, NVDA, AMZN, GOOGL, DIS, JPM, BAC, JNJ,
PFE, UNH, XOM, WMT, KO, CAT). Calls from 2018 to 2025. Change the sample in `src/config.py`.

## Methodology (summary; details in `documentation/methodology.md`)
1. **Text processing:** split each call into *prepared remarks* and *Q&A* using speaker turns, and drop operator text.
2. **Sentiment:** LM tone = (pos - neg)/(pos + neg); LM uncertainty = % uncertainty words; FinBERT tone = mean of P(pos) - P(neg) over sentences. The LLM tone and uncertainty scores are optional, at temperature 0 with a fixed prompt.
3. **Event study:** day 0 is the first trading day on which the market can react (calls at or after 4pm move to the next day). Market-model abnormal returns are estimated on days [-250, -30] against SPY. Outcomes are CAR[0,+1], CAR[0,+4], the post-call drift CAR[+2,+21], and log(post/pre volatility).
4. **Benchmark models** (as in the proposal): M1 financial only (SUE, revenue growth, log dollar volume, pre-call run-up, VIX); M2 adds LM dictionary; M3 adds AI sentiment; M4 adds both. Standard errors are HC1, and a firm fixed-effects version with clustered SEs is a robustness check.
5. **Out of sample:** an expanding window by calendar year (train on calls before year Y, test on year Y, for Y >= 2021), with no random splits. We report OOS R² against the historical mean, RMSE, hit rate, and a Clark-West test against M1.
6. **Trading rule:** take a market-hedged long or short position from the close of day +1 to day +21 based on the forecast drift, with 10 bp costs.

## Reproduce the analysis (Windows PowerShell)
```powershell
git clone https://github.com/ajester1/Team8-Earnings-Call-Sentiment.git
cd .\Team8-Earnings-Call-Sentiment
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# SEC asks for a contact in the User-Agent (use your own UMD email)
$env:SEC_USER_AGENT = "BMGT347 Team Project yourname@umd.edu"

python -m pytest -q          # unit tests (about 5 s)
python run_all.py --demo     # optional: full pipeline on synthetic data (about 1 min, no internet)
python run_all.py            # real data: downloads, FinBERT scoring, all tables and figures
streamlit run dashboard/app.py
```
The first real run takes about 30-60 minutes, mostly streaming the transcript dataset and running
FinBERT on a CPU. Every step saves its output, so `python run_all.py --skip-download` reruns the
analysis without downloading again. On macOS or Linux, use `source .venv/bin/activate` and `export SEC_USER_AGENT=...`.

*Optional LLM scores:* `pip install openai`, set `$env:OPENAI_API_KEY="..."`, then rerun. The
LLM columns are added to model M3 automatically. Without a key, the step is skipped.

## Final report and presentation
| Deliverable | File |
|---|---|
| Presentation slides (Dec 8/10) | [Final Presentation](final_report/Can%20AI%20Predict%20Stock%20Performance%20Through%20Earnings-Call%20Sentiment.pptx%20%283%29.pptx) |
| Written report (due Dec 21) | [Final Written Report](final_report/BMGT347%20-%20Final%20Report%20%20%281%29.pdf) |
| AI Workflow Appendix | [AI Workflow](documentation/ai_workflow.md) ([Screenshots](documentation/screenshots/)) |

## Headline results
- **Tone is priced at once.** The most positive third of calls by FinBERT prepared-remarks tone beats the least positive third by **+1.72%** over days 0 to +1 (t = 2.97). All four tone measures show a 1.25-2.24% gap over days 0-1 and 0-4.
- **AI beats the dictionary.** Adding FinBERT to the financial controls is significant (joint p = 0.008). Adding the LM dictionary is not (p = 0.40).
- **Nothing is left to trade.** No measure predicts the drift from day +2 to +21. Out of sample (2021-2025), no model beats the historical mean, and the trading rule's returns are not significant.

## Key outputs
| File | Content |
|---|---|
| `outputs/tables/table1_descriptive_stats.md` | Summary statistics |
| `outputs/tables/table2_sentiment_correlations.md` | LM vs FinBERT (vs LLM) agreement |
| `outputs/tables/table5_regression_*.md` | In-sample regressions M1-M4 for each outcome |
| `outputs/tables/table6_insample_model_comparison.md` | R² gains from sentiment |
| `outputs/tables/table7_event_study_high_minus_low.md` | High- vs low-tone tercile CARs |
| `outputs/tables/table8_oos_forecasts.md` | Out-of-sample model comparison |
| `outputs/tables/table9_trading_rule.md` | Drift trading-rule backtest |
| `outputs/figures/fig1`-`fig6` | Tone over time, LM vs FinBERT, CAR paths, scatter, OOS R², strategy |
| `documentation/ai_workflow.md` | **AI Workflow Appendix** |
| `final_report/` | Final report and presentation |

## Repository structure
```
README.md  requirements.txt  run_all.py  .gitignore
src/            data collection, text processing, sentiment, panel, regressions, event study, OOS
dashboard/      Streamlit app
tests/          pytest unit tests (event timing, market model, LM counts, EDGAR Q4 logic, look-ahead checks)
data/raw/       downloaded data (not committed; recreated by run_all.py)
data/processed/ panel and sentiment scores
outputs/        tables/ and figures/
documentation/  methodology.md, ai_workflow.md
notebooks/      exploratory work
final_report/   report and slides
```
