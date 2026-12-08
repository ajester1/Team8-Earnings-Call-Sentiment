| target | model | N | adj_r2 | r2_gain_vs_M1 |
|---|---|---|---|---|
| CAR[0,+1] | M1 Financial only | 386 | 0.0001 | 0.0000 |
| CAR[0,+1] | M2 + LM dictionary | 386 | 0.0016 | 0.0118 |
| CAR[0,+1] | M3 + AI (FinBERT/LLM) | 386 | 0.0161 | 0.0209 |
| CAR[0,+1] | M4 + LM + AI | 386 | 0.0067 | 0.0219 |
| CAR[0,+1] | M4 firm FE (clustered) | 386 | -0.0028 | 0.0466 |
| CAR[0,+4] | M1 Financial only | 386 | -0.0019 | 0.0000 |
| CAR[0,+4] | M2 + LM dictionary | 386 | -0.0006 | 0.0117 |
| CAR[0,+4] | M3 + AI (FinBERT/LLM) | 386 | 0.0098 | 0.0166 |
| CAR[0,+4] | M4 + LM + AI | 386 | 0.0023 | 0.0197 |
| CAR[0,+4] | M4 firm FE (clustered) | 386 | -0.0029 | 0.0485 |
| Drift CAR[+2,+21] | M1 Financial only | 386 | 0.0149 | 0.0000 |
| Drift CAR[+2,+21] | M2 + LM dictionary | 386 | 0.0090 | 0.0045 |
| Drift CAR[+2,+21] | M3 + AI (FinBERT/LLM) | 386 | 0.0204 | 0.0105 |
| Drift CAR[+2,+21] | M4 + LM + AI | 386 | 0.0154 | 0.0158 |
| Drift CAR[+2,+21] | M4 firm FE (clustered) | 386 | 0.0022 | 0.0367 |
| log(Vol post/pre) | M1 Financial only | 386 | 0.0206 | 0.0000 |
| log(Vol post/pre) | M2 + LM dictionary | 386 | 0.0239 | 0.0134 |
| log(Vol post/pre) | M3 + AI (FinBERT/LLM) | 386 | 0.0165 | 0.0011 |
| log(Vol post/pre) | M4 + LM + AI | 386 | 0.0243 | 0.0188 |
| log(Vol post/pre) | M4 firm FE (clustered) | 386 | 0.0267 | 0.0540 |
