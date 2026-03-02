# MMM Model Evaluation Report

**Generated:** 2026-03-02T12:18:08.114381
**Best Model:** tuned_ridge (alpha=0.1)

---

## 1. Data Split

| Period | Start | End |
|--------|-------|-----|
| Train | 2021-01-02 | 2023-09-30 |
| Test  | 2023-10-07  | 2024-08-31  |

- **Features:** 64
- **Methodology:** 75/25 chronological (train: 2021-01-02 to 2023-09-30, test: 2023-10-07 to 2024-08-31)
- **CV:** Expanding walk-forward temporal CV, 7 folds, 52-week min initial, 13-week step

---

## 2. Performance Metrics

### Train Set

| Metric | Value |
|--------|-------|
| RMSE | 0.1312 |
| MAE | 0.1090 |
| MAPE | 1.0233 |
| WAPE | 1.0071 |
| R2 | 0.9929 |

### Test Set

| Metric | Value |
|--------|-------|
| RMSE | 0.4447 |
| MAE | 0.3202 |
| MAPE | 2.7698 |
| WAPE | 2.7002 |
| R2 | 0.9423 |

### Walk-Forward CV

| Metric | Mean | Std |
|--------|------|-----|
| RMSE | 0.3865 | 0.1761 |
| MAPE (%) | 2.77 | 1.39 |
| Folds | 7 | — |

---

## 3. Diagnostics

| Diagnostic | Value | Interpretation |
|------------|-------|----------------|
| Durbin-Watson | 1.1879 | Positive autocorrelation |
| Shapiro-Wilk | stat=0.8248, p=0.0000 | Non-normal (p ≤ 0.05) |

---

## 4. MAPE by Quarter (Seasonal Bias Check)

| Quarter | MAPE (%) |
|---------|----------|
| 2021Q1 | 1.36% |
| 2021Q2 | 0.94% |
| 2021Q3 | 1.14% |
| 2021Q4 | 0.90% |
| 2022Q1 | 0.86% |
| 2022Q2 | 1.09% |
| 2022Q3 | 0.94% |
| 2022Q4 | 0.91% |
| 2023Q1 | 0.90% |
| 2023Q2 | 1.31% |
| 2023Q3 | 0.91% |
| 2023Q4 | 3.50% |
| 2024Q1 | 2.36% |
| 2024Q2 | 1.51% |
| 2024Q3 | 4.13% |

---

## 5. Model Comparison

| Model | Test RMSE | Test MAPE (%) | Test R² | CV RMSE | Best |
|-------|-----------|---------------|---------|---------|------|
| baseline_ridge | 0.4988 | 3.37 | 0.9274 | 0.4009 |  |
| tuned_ridge | 0.4447 | 2.77 | 0.9423 | 0.3865 | Yes |
| elasticnet | 0.4874 | 3.18 | 0.9307 | 0.3710 |  |
| gradient_boosting | 1.2639 | 7.45 | 0.5339 | 0.8131 |  |

---

## 6. Visualisations

- `actual_vs_predicted.png`
- `residual_analysis.png`
- `feature_importance.png`
- `channel_contributions.png`
- `model_comparison.png`
- `walk_forward_cv.png`

---

## 7. Limitations

- special_event coefficient estimated from n=3 observations; event_2 (2022-11-12) confounded with Veterans Day 2022 (+29.6% lift).
- Individual Facebook/Youtube coefficients unstable (VIF=18.4); total_digital_spend aggregate is more reliable.
- Data normalisation scope unconfirmed; ROI requires back-transformation to original spend units.
- Gradient Boosting cannot extrapolate beyond training spend levels — not valid for budget scenarios outside training range.
- Bayesian MMM recommended as next step for uncertainty quantification.
