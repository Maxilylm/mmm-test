# Media Mix Modeling - Final Report

## Executive Summary

Built an end-to-end Media Mix Modeling pipeline from 192 weeks of marketing data (Jan 2021 - Aug 2024). The best model (Ridge Regression, alpha=1) achieves **R² = 0.907 on the held-out test set** with RMSE of 0.45, accurately decomposing sales into baseline, trend/seasonality, media, and holiday contributions.

## Data Overview

| Metric | Value |
|--------|-------|
| Time Period | Jan 2021 - Aug 2024 |
| Granularity | Weekly |
| Observations | 192 |
| Target Variable | y (sales/revenue) |
| Media Channels | 8 (Facebook, Instagram, TikTok, Twitter, Youtube, TV, Radio, OOH) |
| Events | 3 binary indicators |
| Holidays | 6 US holidays |

## Key Data Findings

1. **Facebook-Youtube collinearity** (r=0.972): Bundled into a single `digital_total` composite feature
2. **Negative spend values**: 8 weeks in Facebook, 4 in Youtube — clipped to zero
3. **Zero-inflated offline channels**: TV/Radio/OOH have 65-70% zero weeks (pulsed media)
4. **Strong seasonality**: Q4 is +16% above average, Q3 is -14% below
5. **Upward trend**: +15% growth from 2021 to 2023

## Feature Engineering

Applied MMM-standard transformations:

1. **Adstock (carry-over)**: Geometric decay with channel-specific rates
   - Facebook/Youtube: 0.60 (slow decay, ~2-week half-life)
   - TikTok: 0.30 (fast decay, short memory)
   - TV: 0.50, Radio: 0.45, OOH: 0.40

2. **Hill Saturation (diminishing returns)**: S-curve transformation
   - Strong saturation: TikTok (alpha=3.0), Instagram (alpha=2.5)
   - Moderate: Facebook/Youtube/Twitter (alpha=2.0)
   - Gentle: TV/Radio/OOH (alpha=1.5)

3. **Channel Bundling** (to handle multicollinearity):
   - `digital_total_sat` = Facebook + Youtube (r=0.97 collinearity)
   - `social_mid_sat` = Instagram + Twitter
   - `offline_total_sat` = TV + Radio + OOH

4. **Trend/Seasonality**: Linear trend, Fourier harmonics (month/week sin/cos), Q4 and summer flags

5. **Holidays**: Thanksgiving + Veterans Day (high impact), minor holiday composite, Thanksgiving lead/lag

**Total features**: 20

## Model Results

| Model | Val RMSE | Test RMSE | Test R² | CV RMSE |
|-------|----------|-----------|---------|---------|
| **Ridge (alpha=1)** | **0.6485** | **0.4478** | **0.907** | 0.70 ± 0.19 |
| Ridge (alpha=10) | 0.6671 | 0.4496 | 0.906 | 0.68 ± 0.18 |
| Ridge (alpha=100) | 0.9321 | 0.5670 | 0.851 | 1.01 ± 0.38 |
| Random Forest | 1.1763 | 0.8941 | 0.629 | 1.00 ± 0.31 |
| Gradient Boosting | 0.8834 | 0.8073 | 0.697 | 0.86 ± 0.17 |

**Selected: Ridge (alpha=1)** — best validation performance, fully interpretable, all media coefficients positive.

## Channel Contribution Analysis

Top model coefficients (Ridge, standardized):
1. **social_mid_sat** (Instagram+Twitter): 0.536
2. **offline_total_sat** (TV+Radio+OOH): 0.366
3. **digital_total_sat** (Facebook+Youtube): 0.333
4. **trend**: 0.301
5. **fb_tiktok_interaction**: 0.297
6. **TikTok_sat**: 0.263

All media coefficients are **positive** — consistent with MMM theory (more spend → more sales).

## Validation Checks

- [x] Time-based split (no data leakage from future periods)
- [x] All media coefficients positive
- [x] Negative spend values clipped before transformation
- [x] Facebook/Youtube collinearity handled via bundling
- [x] TimeSeriesSplit cross-validation used
- [x] Ridge regularization prevents overfitting (192 obs, 20 features)

## Artifacts

| File | Description |
|------|-------------|
| `src/processing.py` | Feature engineering pipeline |
| `src/model.py` | Model training and evaluation |
| `src/evaluate.py` | Visualization generation |
| `dashboard/app.py` | Interactive Streamlit dashboard |
| `api/app.py` | FastAPI prediction endpoint |
| `models/best_model.joblib` | Saved Ridge model |
| `models/scaler.joblib` | Feature scaler |
| `models/model_metadata.json` | Full results and metadata |
| `reports/eda_report.md` | Detailed EDA report |
| `reports/figures/` | All evaluation plots |

## How to Run

### Dashboard
```bash
cd "/Users/maximolorenzoylosada/Documents/mmm test"
streamlit run dashboard/app.py
# Opens at http://localhost:8501
```

### API
```bash
uvicorn api.app:app --reload
# Available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### Docker
```bash
docker-compose up
# Dashboard: http://localhost:8501
# API: http://localhost:8000
```

## Limitations & Next Steps

1. **Adstock/saturation parameters are fixed**: Consider Bayesian MMM (PyMC-Marketing) to jointly optimize decay rates and Hill parameters with the regression
2. **Event flags have 1 occurrence each**: Too sparse for reliable estimation
3. **Christmas_Day holiday may be misaligned** (flagged on Dec 31 instead of Dec 25 week)
4. **No external regressors**: Consider adding macroeconomic indicators, competitor activity, or weather data
5. **Budget optimization is simulation-based**: A constrained optimization solver could find the true optimal allocation
