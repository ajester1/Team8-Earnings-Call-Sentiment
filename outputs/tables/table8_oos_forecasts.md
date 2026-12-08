| target | model | N test | OOS R2 % | RMSE % | Hit rate % | CW stat vs M1 | CW p-value |
|---|---|---|---|---|---|---|---|
| car_0_1 | Hist. mean | 243 | 0.0000 | 5.4820 |  |  |  |
| car_0_1 | M1 Financial only | 243 | -3.8840 | 5.5880 | 49.3830 |  |  |
| car_0_1 | M2 + LM dictionary | 243 | -7.0710 | 5.6730 | 46.5020 | -0.7580 | 0.7760 |
| car_0_1 | M3 + AI (FinBERT/LLM) | 243 | -4.9910 | 5.6170 | 50.6170 | 1.1850 | 0.1180 |
| car_0_1 | M4 + LM + AI | 243 | -8.1690 | 5.7020 | 51.0290 | 0.1510 | 0.4400 |
| car_0_4 | Hist. mean | 243 | 0.0000 | 6.3100 |  |  |  |
| car_0_4 | M1 Financial only | 243 | -4.0250 | 6.4350 | 46.5020 |  |  |
| car_0_4 | M2 + LM dictionary | 243 | -6.1940 | 6.5020 | 41.9750 | -0.0860 | 0.5340 |
| car_0_4 | M3 + AI (FinBERT/LLM) | 243 | -4.2220 | 6.4410 | 48.5600 | 1.1160 | 0.1320 |
| car_0_4 | M4 + LM + AI | 243 | -6.0200 | 6.4970 | 46.0910 | 0.5880 | 0.2780 |
| car_2_21 | Hist. mean | 243 | 0.0000 | 6.1170 |  |  |  |
| car_2_21 | M1 Financial only | 243 | -0.6470 | 6.1370 | 55.1440 |  |  |
| car_2_21 | M2 + LM dictionary | 243 | -2.5520 | 6.1950 | 51.4400 | -0.4080 | 0.6580 |
| car_2_21 | M3 + AI (FinBERT/LLM) | 243 | -1.3230 | 6.1580 | 52.6750 | 0.5090 | 0.3050 |
| car_2_21 | M4 + LM + AI | 243 | -3.5520 | 6.2250 | 51.8520 | 0.6570 | 0.2560 |
| vol_change | Hist. mean | 243 | 0.0000 | 32.8170 |  |  |  |
| vol_change | M1 Financial only | 243 | -32.8370 | 37.8240 | 52.6750 |  |  |
| vol_change | M2 + LM dictionary | 243 | -42.4440 | 39.1670 | 53.9090 | -0.5710 | 0.7160 |
| vol_change | M3 + AI (FinBERT/LLM) | 243 | -34.2800 | 38.0280 | 50.6170 | -2.5300 | 0.9940 |
| vol_change | M4 + LM + AI | 243 | -45.6340 | 39.6040 | 51.0290 | -0.5850 | 0.7210 |

Expanding window, test years 2021+. OOS R2 relative to the training-sample mean. Clark-West: one-sided test that the model beats M1 (nested).
