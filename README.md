# Beyond MASE: Spike Detection and Interval Calibration in Zero-Shot PM2.5 Forecasting for Indian Cities

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code and results for the manuscript of the same title (under review, AIDL-HCSY 2027).

**Authors:** Chaitanya Jhade, Atharva Khewle, Prasad Satpute, Hringkesh Singh, Himani Deshpande
Department of Artificial Intelligence and Data Science, Thadomal Shahani Engineering College, Mumbai, India
Contact: chaitanyajhade99@gmail.com, Himani.deshpande@thadomal.org

## Summary

Time series foundation models can forecast a series they were never trained on. This repository evaluates four zero-shot models, Chronos Bolt Small, Chronos Bolt Base, Chronos 2 and TimesFM 2.5, against seven trained and naive baselines for daily PM2.5 forecasting in nine Indian cities, using rolling-origin, time-ordered splits over 2018, 2019 and the first half of 2020 (including the COVID-19 lockdown).

Beyond mean absolute scaled error (MASE), the study measures two properties that matter for public health alerts: how often each model flags a day above the city's own high-pollution threshold, and how often its prediction interval contains the true value, broken down by season, lockdown and pollution level.

Main findings:

1. Chronos 2 has the lowest average error at every horizon, with TimesFM 2.5 statistically indistinguishable from it. Chronos 2 is 7.3, 16.2 and 19.4 percent better than persistence at 1, 3 and 7 days.
2. Average error does not predict alert usefulness. At one day ahead, persistence flags more high-pollution days (recall 0.428) than any foundation model (0.214 to 0.302).
3. Globally calibrated 80 percent intervals cover only 38 to 54 percent of high-pollution days for the foundation models (24 to 54 percent across all models). A level-scaled conformal step raises this to 67 to 83 percent across all models.
4. The pattern is the same for the Chronos family and for TimesFM, a decoder-only model from a different family.

## Data

The data are the Central Pollution Control Board daily records packaged on Kaggle as [Air Quality Data in India (2015 to 2020)](https://www.kaggle.com/rohanrao/air-quality-data-in-india) (`city_day.csv`). The data are not redistributed here; download them from Kaggle and check the dataset page for its terms of use.

Cities were chosen before any model was run, using two fixed rules: monitoring began on or before 1 July 2017, and PM2.5 coverage is at least 89 percent. Nine of 26 candidate cities qualify (Mumbai, for example, has only 39 percent coverage).

| City | History from | PM2.5 coverage |
| :--- | :---: | :---: |
| Delhi | Jan 2015 | 99.9% |
| Jaipur | Jun 2017 | 98.9% |
| Thiruvananthapuram | Jun 2017 | 96.2% |
| Lucknow | Jan 2015 | 94.9% |
| Hyderabad | Jan 2015 | 94.3% |
| Chennai | Jan 2015 | 94.2% |
| Bengaluru | Jan 2015 | 92.7% |
| Gurugram | Nov 2015 | 90.8% |
| Amritsar | Feb 2017 | 89.5% |

## Evaluation protocol

| Item | Setting |
| :--- | :--- |
| Horizons | 1, 3 and 7 days ahead |
| Test folds | 2018, 2019, and 1 Jan to 30 Jun 2020 (training always ends before the test year) |
| Calibration window | the 365 days before each test year |
| High-pollution day | observed PM2.5 above the city's training-period 90th percentile |
| Interval levels | 80 percent (primary) and 90 percent |
| Lockdown stratum | 25 Mar to 31 May 2020 |
| Foundation model context | up to 512 days, forecast origin skipped if fewer than 14 valid readings |
| Uncertainty | 95 percent confidence intervals from a city-level bootstrap, 2,000 resamples |
| Significance | Diebold-Mariano with Harvey-Leybourne-Newbold correction, Holm adjusted per city, plus pooled Stouffer test |
| Seeds | global seed 0; LSTM averaged over seeds 0, 1 and 2 |

Models:

| Class | Models |
| :--- | :--- |
| Naive | persistence (last observation, forward-filled), seven-day average, monthly climatology |
| Statistical | simple exponential smoothing, smoothing weight chosen on training data only |
| Trained | ridge regression and gradient boosting (HistGradientBoosting, 300 iterations, learning rate 0.05, absolute error loss), both predicting the residual to persistence; one pooled LSTM (64 hidden units, 30 day input window, city embedding) |
| Zero-shot foundation | `amazon/chronos-bolt-small`, `amazon/chronos-bolt-base`, `amazon/chronos-2`, TimesFM 2.5 (200M, `google/timesfm-2.5-200m-pytorch`) |

TimesFM cannot accept missing values, so inside each context window leading gaps are dropped and interior gaps are linearly interpolated. The Chronos models receive gaps as missing values. This is the only preprocessing difference between the foundation models.

Interval methods compared: global conformal, seasonal conformal, rolling conformal, level-scaled conformal (residuals scaled by max(forecast, 10 ug/m3)), and, for foundation models, their native quantile output.

## Results

All values below come from `results_revision/summary.txt` (20 valid city-fold combinations, 16,874 common test rows). Confidence intervals are in the notebook outputs and in the paper.

### MASE, mean over nine cities

| Model | 1 day | 3 days | 7 days |
| :--- | :---: | :---: | :---: |
| Chronos 2 | **0.600** | **0.562** | **0.537** |
| TimesFM 2.5 | 0.604 | 0.566 | 0.539 |
| Chronos Bolt Base | 0.611 | 0.575 | 0.548 |
| Chronos Bolt Small | 0.616 | 0.576 | 0.550 |
| Gradient boosting | 0.604 | 0.573 | 0.561 |
| Ridge regression | 0.611 | 0.581 | 0.563 |
| LSTM | 0.607 | 0.588 | 0.577 |
| Exponential smoothing | 0.648 | 0.607 | 0.582 |
| Persistence | 0.653 | 0.676 | 0.676 |
| Seven-day average | 0.772 | 0.627 | 0.602 |
| Monthly climatology | 1.489 | 1.061 | 0.939 |

Chronos 2 beats persistence by 7.3 percent (95% CI 5.2 to 9.1) at one day, 16.2 percent (14.4 to 18.0) at three days and 19.4 percent (16.9 to 22.1) at seven days. At one day it is significantly better in only 2 of 9 cities individually, but the pooled Stouffer test is highly significant (z = 7.79).

### High-pollution day detection at 1 day ahead

206 positive days out of 5,626 pooled test days (3.7 percent). Precision, recall and F1 are computed per city and then averaged, so averaged F1 need not equal the harmonic mean of averaged precision and recall. Pooled F1 and PR-AUC use counts pooled over all cities; PR-AUC scores each day by forecast divided by the city's threshold and does not depend on the alert threshold.

| Model | Recall | Precision | F1 (per city) | F1 (pooled) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Persistence | 0.428 | 0.419 | 0.494 | 0.527 | 0.418 |
| Exponential smoothing | 0.389 | 0.395 | 0.456 | 0.508 | 0.421 |
| Chronos Bolt Small | 0.302 | 0.402 | 0.392 | 0.474 | 0.444 |
| Chronos 2 | 0.240 | 0.437 | 0.401 | 0.422 | 0.451 |
| Chronos Bolt Base | 0.262 | 0.424 | 0.373 | 0.426 | 0.438 |
| Gradient boosting | 0.214 | 0.426 | 0.365 | 0.431 | 0.454 |
| LSTM | 0.187 | 0.412 | 0.336 | 0.395 | 0.451 |
| TimesFM 2.5 | 0.214 | 0.382 | 0.311 | 0.380 | 0.438 |

Persistence has the highest recall and F1, but its PR-AUC is the lowest of the main models, so its advantage comes from flagging more days rather than ranking risky days better. At 3 and 7 days recall falls below 10 percent for all foundation models. Per-city F1 is unstable in the 2020 fold, which has only 12 positive days: per-city F1 is 0.50 to 0.66 there, while pooled F1 is 0.13 to 0.38 (`event_detection_pooled_by_fold.csv`).

### Coverage of nominal 80 percent intervals

| Model and method | All days | Winter | Lockdown | High-pollution days |
| :--- | :---: | :---: | :---: | :---: |
| Gradient boosting, global (1 day) | 0.84 | 0.71 | 0.94 | 0.43 |
| Gradient boosting, level-scaled (1 day) | 0.82 | 0.83 | 0.79 | 0.76 |
| Chronos 2, global (1 day) | 0.85 | 0.72 | 0.94 | 0.46 |
| Chronos 2, native (1 day) | 0.80 | 0.81 | 0.78 | 0.65 |
| Chronos 2, level-scaled (1 day) | 0.81 | 0.81 | 0.79 | 0.72 |
| TimesFM, global (1 day) | 0.84 | 0.71 | 0.94 | 0.46 |
| TimesFM, native (1 day) | 0.82 | 0.81 | 0.82 | 0.67 |
| TimesFM, level-scaled (1 day) | 0.80 | 0.80 | 0.80 | 0.75 |
| Gradient boosting, global (7 days) | 0.85 | 0.71 | 0.94 | 0.45 |
| Gradient boosting, level-scaled (7 days) | 0.81 | 0.82 | 0.81 | 0.69 |
| Chronos 2, global (7 days) | 0.85 | 0.73 | 0.94 | 0.51 |
| Chronos 2, native (7 days) | 0.78 | 0.80 | 0.75 | 0.76 |
| Chronos 2, level-scaled (7 days) | 0.81 | 0.82 | 0.80 | 0.72 |
| TimesFM, global (7 days) | 0.85 | 0.74 | 0.93 | 0.52 |
| TimesFM, native (7 days) | 0.81 | 0.82 | 0.80 | 0.76 |
| TimesFM, level-scaled (7 days) | 0.81 | 0.81 | 0.79 | 0.78 |

Global intervals look calibrated on all days (about 0.84 to 0.85) but cover only about half of high-pollution days. "About half" refers to the global intervals. The models' own native quantile intervals cover 65 to 76 percent of those days, a different quantity. Full tables for all models, the 90 percent level, the seasonal and rolling variants and a by-fold breakdown are in `summary.txt` and `interval_rows.csv.gz`.

## Reproducing the results

The results were produced on Google Colab with a GPU (Python 3.13, NumPy 2.4.6, pandas 2.2.3, PyTorch 2.14.1 with CUDA, device `cuda`). Other versions should work but may change low-order digits.

1. Open `pm25_foundation_model_evaluation.ipynb` in Google Colab and select a GPU runtime (T4 or better).
2. Run all cells. When asked, upload the Kaggle archive or `city_day.csv`. To run locally, set `CFG["DATA_PATH"]` in the setup cell instead.
3. Outputs are written to `results/`: `summary.txt`, `city_audit.csv`, `test_rows_point.csv.gz`, `interval_rows.csv.gz`, `event_detection_pooled.csv`, `event_detection_pooled_by_fold.csv`, `fig1_mase.png`, `fig2_coverage_*.png`, `fig3_example_*.png`, `fig4_missingness.png` and `meta.json`. Model forecasts are cached in pickle files so an interrupted run can resume.

Local install: `pip install -r requirements.txt` (TimesFM is installed from its GitHub repository). To skip TimesFM, set `RUN_TIMESFM=False` in the setup cell. A reduced debugging run is available through `CFG["SMOKE"]`; it uses a mock forecaster and must not be used for reported results.

The archived output of the run reported in the paper is in `results_revision/summary.txt`.

## Limitations

- Only two foundation model families (Chronos and TimesFM) were tested; other architectures were not.
- Only nine of 26 candidate cities passed the selection rule; sparser cities are not represented.
- The foundation models' pretraining data may include series similar to Indian air quality data.
- Event detection rests on about 206 positive days per horizon, and only 12 in the 2020 fold. Bootstrap intervals use only nine cities.
- Only past PM2.5 values are used; meteorological covariates such as wind speed are not.
- TimesFM received interpolated gaps while the Chronos models did not.

## Repository contents

```
README.md                                # this file
LICENSE                                  # MIT
requirements.txt                         # Python dependencies
pm25_foundation_model_evaluation.ipynb   # full pipeline: data, models, metrics, figures
results_revision/summary.txt             # archived output of the reported run
results_revision/event_detection_pooled.csv
results_revision/event_detection_pooled_by_fold.csv
```

## Citation

The manuscript is under review. Until it is published, please cite the repository:

```bibtex
@misc{jhade2026beyondmase,
  title        = {Beyond {MASE}: Spike Detection and Interval Calibration in Zero-Shot {PM2.5} Forecasting for Indian Cities},
  author       = {Jhade, Chaitanya and Khewle, Atharva and Satpute, Prasad and Singh, Hringkesh and Deshpande, Himani},
  year         = {2026},
  howpublished = {\url{https://github.com/chaitanyajhade99/pm25-foundation-model-evaluation}},
  note         = {Manuscript under review}
}
```

## References

1. A. F. Ansari et al., "Chronos: Learning the language of time series," arXiv:2403.07815, 2024.
2. A. Das, W. Kong, R. Sen, and Y. Zhou, "A decoder only foundation model for time series forecasting," arXiv:2310.10688, 2023.
3. Amazon Web Services, "Fast and accurate zero shot forecasting with Chronos Bolt and AutoGluon," AWS Machine Learning Blog, Nov. 2024.
4. A. F. Ansari et al., "Chronos 2: From univariate to universal forecasting," arXiv:2510.15821, 2025.
5. J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, "Distribution free predictive inference for regression," J. Amer. Statist. Assoc., vol. 113, no. 523, pp. 1094 to 1111, 2018.
6. I. Gibbs and E. Candes, "Adaptive conformal inference under distribution shift," NeurIPS, vol. 34, 2021.
7. F. X. Diebold and R. S. Mariano, "Comparing predictive accuracy," J. Bus. Econ. Statist., vol. 13, no. 3, pp. 253 to 263, 1995.
8. D. Harvey, S. Leybourne, and P. Newbold, "Testing the equality of prediction mean squared errors," Int. J. Forecast., vol. 13, no. 2, pp. 281 to 291, 1997.
9. R. Rao, "Air Quality Data in India (2015 to 2020)," Kaggle, 2020. Data originally published by the Central Pollution Control Board, Government of India.

The full reference list is in the paper.
