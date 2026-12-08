# AI Workflow Appendix

> Guiding rule from the course: *we may delegate work to AI, but not responsibility for correctness.*
> Every AI-generated module below was tested (unit tests and a synthetic-data run with a known answer)
> and reviewed by the team before use.

## A. Tools and what each was used for
| Tool | Used for |
|---|---|
| Claude (Anthropic) | Pipeline architecture, Python code for all `src/` modules, unit tests, synthetic test data, dashboard, documentation drafts |
| ChatGPT | Research design and methodology discussion (proposal stage), interpretation of results, report editing *(team: add specifics)* |
| FinBERT (ProsusAI/finbert) | **Measurement tool:** sentence-level sentiment scores |
| LLM API (optional) | **Measurement tool:** tone and uncertainty scores per call section |

## B. Pipeline / agent architecture
```
collect_transcripts ─┐
collect_prices ──────┼─> text_utils (prepared vs Q&A) ─> sentiment_lm ─────┐
collect_fundamentals ┘                                  sentiment_finbert ─┼─> build_panel ─> regressions
                                                        sentiment_llm* ────┘        │         event_study
                                                                                    │         oos_forecast
                                                                                    └──────> dashboard
```
Each module reads the previous step's saved files and writes its own outputs (parquet, CSV, PNG), so
every step can be inspected and rerun on its own. `run_all.py` passes control between them in order
and stops at the first failure. *The LLM step is optional.

## C. Representative prompts
All prompts below are quoted verbatim from the AI sessions.

**1. Whole-pipeline build (Claude).** The project proposal was attached:
> "using these two docs, completre the assignment and guide me through the process of uploading it"
> *(attached: course Final Project Guidelines PDF, GitHub/Codex tutorial)*

The AI followed the proposal's design: earnings-call sentiment, LM dictionary vs AI, benchmark
models M1-M3, 1-day and 5-day event windows, an out-of-sample comparison, and a dashboard. It wrote the
pipeline in modules, tested it on synthetic data (its sandbox had no internet access), and handed us
the run instructions. We ran everything on real data ourselves.

**2. Keeping a human in control of each step:**
> "lets go step by step, eacht ime tell me what i need to do for the enxt step and only give the next when i say go"

This made the AI hand over one step at a time (environment → tests → demo run → real run →
review of results). We checked each output before moving on, and that is how bug D4 was caught.

**3. Diagnosing the first real-data run:** we pasted all output tables and figures from the first
run and asked the AI to review them. It flagged the LM = 0 / FinBERT ≈ 0 cluster in Fig. 2 and
AMZN's outlier uncertainty, then wrote a read-only diagnostic (`check_sections.py`). We ran it and
pasted the output back. See D4 and screenshots 03-04.

**4. LLM sentiment-scoring prompt (a measurement instrument, not a coding prompt).** Full text is in `src/sentiment_llm.py`:
> "You are a financial analyst reading part of a company's quarterly earnings call. Rate ONLY the
> language of company management... Do not use any outside knowledge of the company, its stock
> price, or events after the call. Return JSON with keys tone (−1 to 1), uncertainty (0 to 1), reason."

It runs at temperature 0, and raw responses are cached in `data/processed/llm_cache.jsonl` for audit.
We did not use an API key in the final run, so the reported results use the LM dictionary and FinBERT.

*(Team: add any prompts you used in ChatGPT, e.g. for the proposal or interpreting results.)*

## D. Cases where AI output was wrong or incomplete, and how we caught it
| # | What the AI produced | How it was detected | Correction |
|---|---|---|---|
| 1 | FinBERT sentence sampling seeded with Python's built-in `hash((symbol, year, quarter, seed))`. | Unit test `test_finbert_sampling_seed_is_reproducible_across_runs` ran the seed function in 3 separate processes and got 3 different values. A re-run of the original code gives seeds 1876971705, 1876091296 and 2843792660 for the same call (screenshot 01). Python randomizes string hashing per process, so the FinBERT scores would have changed on every run. | Replaced with `zlib.crc32(...)`, which is stable. The test now passes, and the same seed comes back on every run (screenshot 02). |
| 2 | Q4 EPS derived as full-year (10-K) − nine-month (Q3 10-Q) with no check for stock splits. | Unit test with a fake SEC filing containing a 2:1 split between the Q3 10-Q and the 10-K gave Q4 EPS = −2.0 (pre-split 9M minus post-split FY). This would affect firms like NVDA and WMT. | `build_panel.py` now sets SUE to missing when a split falls between the quarter and the 10-K filing. The test documents the case. |
| 3 | The first synthetic test data made earnings surprises depend strongly on the same latent tone as the transcript. | On the demo run, M2/M3 showed almost no gain over M1 even though tone drove returns by design. The data generator, not the code, was hiding the effect. | Made the synthetic SUE noisier so the text carries extra information. The pipeline then recovered it: CAR[0,+1] R² rose from 0.02 (M1) to 0.37 (M3), with OOS R² of about 37%. The drift, which was pure noise, showed no out-of-sample skill, as it should. |
| 4 | Prepared-remarks / Q&A splitter: Q&A started at the first Operator turn mentioning questions after *any* non-operator turn. | First run on real data: the LM-vs-FinBERT scatter (Fig. 2) showed a stack of calls at LM tone = 0, FinBERT ≈ 0, and AMZN had uncertainty twice every other sector. A diagnostic script (`check_sections.py`) found 40 calls with under 400 words of prepared remarks and 40 calls with no Q&A detected. Three causes: (a) participant lists at the top of transcripts counted as management speech, so the operator's opening line ("…there will be a question-and-answer session") started the Q&A, e.g. AMZN 2019 Q3 had 21 prepared words; (b) Walmart's live calls are Q&A-only (remarks are pre-recorded), and the fallback relabeled the whole Q&A as prepared remarks; (c) operator wording such as "open the line for questions" was missed (11 UNH calls had no Q&A). | Q&A now starts at the first operator turn mentioning questions after ≥300 words of management speech. Calls where the operator opens questions immediately are treated as Q&A-only. Operator labels are matched anywhere in the speaker name. Added 3 unit tests built from these real cases. Only the 65 changed calls were rescored by FinBERT, and all results were regenerated. **Before → after:** calls with under 400 prepared words 40 → 15; calls with no Q&A 40 → 12; Q&A detected in 97% of calls. FinBERT Q&A tone went from insignificant to significant for CAR[0,+1] (t = 1.15 → 2.17), because the bug had been mixing prepared remarks into the "Q&A." Screenshots 03-04. |

## E. Important AI-generated code we modified after review
- `sentiment_finbert.call_seed`: see D1.
- `build_panel`: added the split guard for Q4 SUE (D2).
- `make_demo_data`: changed how the synthetic EPS and revenue depend on tone (D3).
- `text_utils.split_sections`: rewritten after the real-data diagnostic (D4).
- *(Team: list your own edits, e.g. changes to the ticker list, windows or the dashboard.)*

## F. How the final code and results were validated
1. **Unit tests** (`python -m pytest -q`, 15 tests):
   - event-day timing (pre-market, after close, weekend)
   - market-model recovery of known α and β
   - split un-adjustment of prices
   - LM word counting
   - prepared/Q&A splitting, including participant lists, Q&A-only calls and alternative operator wording
   - EDGAR Q4 derivation
   - that out-of-sample scaling uses training data only (no look-ahead)
   - that the Clark-West test detects a true improvement
   - seed reproducibility
2. **Known-answer test:** `python run_all.py --demo` builds synthetic data where tone drives CAR[0,+1] and the drift is noise. The pipeline recovers both: a High−Low CAR[0,+1] of about 3.9% (t ≈ 14), and a drift OOS R² below 0.
3. **Convergent validity:** correlation of LM vs FinBERT tone (Table 2, Fig. 2), about 0.76 for prepared remarks. If they disagreed strongly, that would flag a measurement problem. The aggregate tone series also falls sharply in Q2 2020, the COVID quarter, which is a face-validity check.
4. **Reviewing outputs, not just code:** we inspected each figure on the real-data run. This caught D4, which unit tests on synthetic data could not have found.
5. **Human check:** `python -m src.validation_sample` exports 15 calls (30 sections). Team members rate tone by hand, and `--score` reports the rank correlation of each method with the human ratings. *(Team: report the results here.)*
6. **Reasonableness checks:** coverage and missing-value shares are printed at each step. The checks were: all 15 firms present with 26-32 calls each; average CARs near 0 (0.08% for CAR[0,+1]) with a standard deviation of about 5%, which is normal around earnings; and missing SUE and revenue below 9%.

### Known remaining edge cases (about 1-2% of calls; left as limitations)
- 2 calls (UNH 2024 Q2, MSFT 2025 Q3) are labeled Q&A-only. The operator opened the Q&A with only "[Operator Instructions]", without the word "question".
- XOM 2024 Q1 appears cut off in the source dataset (233 words, no Q&A).
- 5 Walmart calls have no Q&A in the transcript.

We left these as they are rather than change the code after seeing results, so the code in the repo reproduces the reported numbers exactly.

## G. Screenshots
| # | File | Shows |
|---|---|---|
| 01 | `screenshots/01_tests_fail_on_original_code.png` | Unit tests failing on the original AI-generated code (D1, D4) |
| 02 | `screenshots/02_tests_pass_after_fixes.png` | All 15 tests pass after the corrections; the seed is now stable |
| 03 | `screenshots/03_diagnostic_before_fix.png` | Real-data diagnostic exposing the splitter bug (excerpt of our console output) |
| 04 | `screenshots/04_diagnostic_after_fix.png` | After the fix: 65 calls rescored, problem cases 40 → 15 and 40 → 12 |
| 05 | `screenshots/05_dashboard.png` | Streamlit dashboard running on the real results |
| 06 | `screenshots/06_ai_chat.png` | *(Team: screenshot of the AI chat where the pipeline was built and debugged)* |
| 07 | `screenshots/07_github_repo.png` | *(Team: screenshot of the GitHub repo and commit history)* |

![Tests failing on original code](screenshots/01_tests_fail_on_original_code.png)
![Tests passing after fixes](screenshots/02_tests_pass_after_fixes.png)
![Diagnostic before fix](screenshots/03_diagnostic_before_fix.png)
![Diagnostic after fix](screenshots/04_diagnostic_after_fix.png)
