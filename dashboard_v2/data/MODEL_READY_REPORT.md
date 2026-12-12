# NIFTY 50 Correction-Risk Prediction — Model Ready Report

## Executive summary
Selected model: **Logistic Regression**. Its output is an estimated probability of a qualifying correction within the next 20 available dataset observations. The binary decision threshold is 0.585, selected from pooled out-of-fold predictions in the development period.

## Final untouched chronological test
| Metric | Result |
|---|---:|
| Accuracy | 0.764 |
| Precision | 0.546 |
| Recall | 0.877 |
| F1 | 0.673 |
| PR-AUC | 0.696 |
| ROC-AUC | 0.867 |
| Brier score | 0.187 |

Confusion matrix rows actual [0,1], columns predicted [0,1]: `[[230, 89], [15, 107]]`.

## Validation design
A single 15% validation slice was found to contain zero positive labels, so it was not used for model or threshold selection. Instead, four candidate algorithms were compared using five expanding-window time-series folds within the first 85% of observations. Each fold used a 300-observation validation window and a 20-observation gap. Pooled out-of-fold PR-AUC selected the model; threshold was selected using out-of-fold F1, preferring precision >=20% where possible. The final test is the final 15% of observations after a 20-row embargo and was not used for selection.

## Data
- Input rows: 3,069; positive labels: 545 (17.8%).
- Features: 9.
- Missing values: 198, in `usdinr_return_5d_lag1`; median imputation and missingness indicators are fitted inside the pipeline.
- The target horizon means next 20 available dataset observations, not always exactly 20 exchange sessions.

## Probability interpretation
The probability percentage is `predict_proba × 100`. It is a model estimate, not a guaranteed calibrated frequency. Review Brier score and calibration curve. Display risk bands are Low <35%, Moderate 35–60%, High >=60%. Binary classification uses the separate validation-selected threshold 0.585.

## Limitations
This is a historical research prototype, not a trading system or investment recommendation. Dataset limitations remain: 2 March 2024 omission, 198 missing USD/INR values, VIX discrepancies, FX timestamp/coverage uncertainty, and provenance caveats described in the data audit report. Regime shifts and the limited final test period mean performance may vary. Do not interpret accuracy alone; prioritize recall, precision, PR-AUC, missed corrections and false alarms.
