# Exploratory Data Analysis Report
## Media Mix Modeling Dataset

**Generated:** 2026-02-23
**Dataset:** `/data/raw/data_mmm.csv`
**Analyst:** Claude Sonnet 4.6 - EDA Agent

---

## Table of Contents

1. [Dataset Overview](#1-dataset-overview)
2. [Data Quality Report](#2-data-quality-report)
3. [Target Variable Analysis](#3-target-variable-analysis)
4. [Media Channel Analysis](#4-media-channel-analysis)
5. [Correlation and Multicollinearity](#5-correlation-and-multicollinearity)
6. [Seasonality and Trends](#6-seasonality-and-trends)
7. [Zero-Inflation Analysis](#7-zero-inflation-analysis)
8. [Events and Holidays](#8-events-and-holidays)
9. [Key Findings Summary](#9-key-findings-summary)
10. [Recommendations](#10-recommendations)

---

## 1. Dataset Overview

### Quick Stats

| Attribute | Value |
|-----------|-------|
| Rows | 192 |
| Columns | 19 |
| Date Range | 2021-01-02 to 2024-08-31 |
| Frequency | Weekly (every Saturday) |
| Missing Values | 0 (complete dataset) |
| Duplicate Rows | 0 |
| Duplicate Dates | 0 |
| Years Covered | 2021 (full), 2022 (full), 2023 (full), 2024 (partial — 35 weeks) |

### Column Inventory

| Column | Type | Role | Notes |
|--------|------|------|-------|
| date | datetime | Date index | Weekly, Saturdays |
| y | float64 | **Target** | Sales/revenue proxy |
| event_1 | int64 | Event indicator | Fires 1 time |
| event_2 | int64 | Event indicator | Fires 1 time |
| event_3 | int64 | Event indicator | Fires 1 time |
| Facebook | float64 | Digital media | Has 8 negative values |
| Instagram | float64 | Digital media | Clean |
| TikTok | float64 | Digital media | Clean, right-skewed |
| Twitter | float64 | Digital media | Clean |
| Youtube | float64 | Digital media | Has 4 negative values |
| TV | float64 | Offline media | 65.1% zeros |
| Radio | float64 | Offline media | 70.3% zeros |
| OOH | float64 | Offline media | 67.7% zeros |
| New_Year's_Day | int64 | Holiday indicator | 4 occurrences |
| Independence_Day | int64 | Holiday indicator | 4 occurrences |
| Labor_Day | int64 | Holiday indicator | 3 occurrences |
| Veterans_Day | int64 | Holiday indicator | 3 occurrences |
| Thanksgiving | int64 | Holiday indicator | 3 occurrences |
| Christmas_Day | int64 | Holiday indicator | 3 occurrences |

---

## 2. Data Quality Report

### Issue Summary

| Issue Type | Columns Affected | Severity | Recommended Action |
|------------|-----------------|----------|-------------------|
| Negative spend values | Facebook (8), Youtube (4) | **HIGH** | Investigate upstream pipeline; clip to 0 |
| Extreme multicollinearity | Facebook, Youtube | **CRITICAL** | Combine channels or use Bayesian priors |
| Zero-inflation (>50%) | TV, Radio, OOH | **HIGH** | Use flighting dummies + adstock |
| Single-occurrence events | event_1, event_2, event_3 | **LOW** | Remove or consolidate |
| Incomplete year 2024 | date, y | INFO | Collect remaining weeks if possible |
| Missing values | None | NONE | No action needed |

### Negative Values Detail

Facebook and Youtube both contain negative spend values, which is physically impossible for media spend. These values are small in magnitude (max absolute value: Facebook -0.144, Youtube -0.129) but cluster in specific summer periods (July-August), suggesting a potential issue with how seasonality was removed from the raw spend data upstream.

**Facebook negative dates:** 2021-07-24, 2021-07-31, 2023-07-15, 2023-08-12, 2023-08-19, 2023-08-26, 2024-07-20, 2024-07-27

**Youtube negative dates:** 2021-07-31, 2023-08-12, 2023-08-19, 2024-07-27

Note that the negative dates for both channels overlap almost perfectly, reinforcing the finding that Facebook and Youtube are very strongly coupled (see Section 5).

---

## 3. Target Variable Analysis

### Descriptive Statistics

| Statistic | Value |
|-----------|-------|
| Count | 192 |
| Mean | 11.085 |
| Std | 1.702 |
| Min | 7.151 |
| Q25 | 10.048 |
| Median | 11.176 |
| Q75 | 12.149 |
| Max | 16.149 |
| Skewness | 0.055 (near-symmetric) |
| Kurtosis | 0.252 (platykurtic, thin tails) |

### Distribution Character

The target variable y is **approximately normally distributed** — skewness of 0.055 is negligible, and the Q-Q plot (Figure 09) confirms the distribution closely follows a theoretical normal. This is favorable for Gaussian regression models.

### Trend

Over the full 192-week period, y shows a mild upward trend from 2021 to 2023, followed by a slight decline in 2024. The 13-week rolling mean rises from approximately 10.2 (2021 average) to 11.7 (2023 average), a roughly 15% increase over 3 years.

### Autocorrelation

Strong serial dependence is present in y:

| Lag | Autocorrelation |
|-----|----------------|
| 1 week | **0.760** |
| 2 weeks | **0.646** |
| 4 weeks | 0.501 |
| 13 weeks | -0.154 |
| 26 weeks | 0.086 |

The high lag-1 and lag-2 autocorrelation (r > 0.6) indicates either:
- **Media carryover effects** (adstock) — sales continue to be influenced by prior-week media
- **Baseline inertia** — the business has inherent momentum unrelated to media

This must be explicitly modeled. Ignoring autocorrelation will inflate standard errors and bias channel coefficients.

![Target Variable Overview](figures/01_target_overview.png)

---

## 4. Media Channel Analysis

### Summary Statistics by Channel

| Channel | Mean | Std | Min | Max | Skewness | Zeros | Negatives |
|---------|------|-----|-----|-----|----------|-------|-----------|
| Facebook | 0.532 | 0.328 | -0.144 | 1.489 | 0.175 | 0 | **8** |
| Instagram | 1.179 | 0.531 | 0.097 | 2.875 | 0.607 | 0 | 0 |
| TikTok | 1.793 | 1.160 | 0.258 | 6.376 | **1.453** | 0 | 0 |
| Twitter | 1.477 | 0.330 | 0.844 | 2.678 | 0.499 | 0 | 0 |
| Youtube | 0.519 | 0.304 | -0.129 | 1.534 | 0.227 | 0 | **4** |
| TV | 0.273 | 0.387 | 0.000 | 0.998 | 0.920 | **125 (65%)** | 0 |
| Radio | 0.231 | 0.365 | 0.000 | 0.997 | 1.102 | **135 (70%)** | 0 |
| OOH | 0.245 | 0.367 | 0.000 | 0.997 | 1.012 | **130 (68%)** | 0 |

### Key Observations

**TikTok** has the highest spend index on average (mean=1.793) and is notably right-skewed (skewness=1.453), with occasional spike weeks reaching 6.4x the typical range. This suggests burst-heavy campaigns or viral moments.

**Twitter** has the most consistent spend (std=0.330, min=0.844) — it never drops to zero and has the tightest range, suggesting an always-on media strategy.

**Digital channels** (Facebook, Instagram, TikTok, Twitter, Youtube) are active every single week.

**Offline channels** (TV, Radio, OOH) are used in discrete flights — active for roughly one-third of the year and dormant for two-thirds.

### Spend Mix (Mean Share of Total)

| Channel | Mean Spend Share |
|---------|-----------------|
| TikTok | 30.1% |
| Twitter | 24.8% |
| Instagram | 19.8% |
| Facebook | 8.9% |
| Youtube | 8.7% |
| OOH | 4.1% |
| TV | 4.6% |
| Radio | 3.9% |

![Media Channel Time Series](figures/03_media_time_series.png)
![Media Distributions](figures/05_media_distributions.png)

---

## 5. Correlation and Multicollinearity

### Correlations with Target y

| Channel | Pearson r | Interpretation |
|---------|-----------|----------------|
| Facebook | **0.816** | Very strong positive |
| Youtube | **0.805** | Very strong positive |
| Twitter | 0.573 | Moderate positive |
| Instagram | 0.547 | Moderate positive |
| TikTok | 0.366 | Weak-moderate positive |
| Radio | 0.164 | Weak positive |
| TV | 0.072 | Negligible |
| OOH | 0.062 | Negligible |

Facebook and Youtube are the strongest individual predictors of y, but their near-perfect mutual correlation (r=0.972) means the regression model cannot attribute effects to each independently.

### Multicollinearity: Variance Inflation Factors

| Channel | VIF | Severity |
|---------|-----|----------|
| Youtube | **80.1** | SEVERE (>10 = problematic) |
| Facebook | **68.9** | SEVERE |
| Twitter | 13.0 | HIGH |
| Instagram | 7.8 | MODERATE |
| TikTok | 3.8 | Acceptable |
| TV | 1.5 | None |
| OOH | 1.5 | None |
| Radio | 1.5 | None |

A VIF above 10 indicates serious multicollinearity. Facebook and Youtube's VIF scores of 68.9 and 80.1 are extremely high, meaning their variance is nearly entirely explained by each other. Any coefficient estimates for these two channels in a standard regression model will be unreliable, unstable, and highly sensitive to small data changes.

### High-Correlation Channel Pairs

| Channel A | Channel B | Correlation | Severity |
|-----------|-----------|-------------|----------|
| Facebook | Youtube | 0.972 | SEVERE |
| Twitter | Youtube | 0.601 | Moderate |
| Facebook | Twitter | 0.591 | Moderate |
| Instagram | Youtube | 0.557 | Moderate |
| Facebook | Instagram | 0.530 | Moderate |

The offline channels (TV, Radio, OOH) show near-zero correlation with each other and slight negative correlation with digital channels, suggesting orthogonal media strategies (digital runs year-round; offline runs in specific campaign bursts).

![Correlations](figures/02_correlations.png)
![VIF Analysis](figures/06_vif_multicollinearity.png)

---

## 6. Seasonality and Trends

### Annual Averages

| Year | Mean y | Std | Min | Max | Weeks |
|------|--------|-----|-----|-----|-------|
| 2021 | 10.18 | 1.71 | 7.15 | 14.27 | 52 |
| 2022 | 11.32 | 1.35 | 8.52 | 15.24 | 53 |
| 2023 | 11.73 | 1.83 | 7.50 | 16.15 | 52 |
| 2024 | 11.13 | 1.44 | 7.86 | 13.42 | 35 (partial) |

Consistent year-over-year growth from 2021 to 2023 (+15.2%). 2024 appears lower, but this is partly explained by the data ending in August (Q3), which is seasonally the weakest quarter.

### Quarterly Seasonality

| Quarter | Mean y | vs. Overall Mean | Characterization |
|---------|--------|-----------------|-----------------|
| Q1 | 11.01 | -0.07 | Near-average |
| Q2 | 11.28 | +0.20 | Slightly above |
| Q3 | **9.54** | **-1.54 (-14%)** | Trough |
| Q4 | **12.81** | **+1.72 (+16%)** | Peak |

### Monthly Seasonality

| Month | Mean y | Relative |
|-------|--------|---------|
| January | 11.63 | Above average |
| February | 10.58 | Below average |
| March | 10.76 | Below average |
| April | 11.40 | Near average |
| May | 11.52 | Above average |
| June | 10.92 | Near average |
| **July** | **9.14** | **Lowest** |
| August | 9.67 | Low |
| September | 9.97 | Below average |
| October | 11.66 | Above average |
| **November** | **13.82** | **Highest** |
| December | 13.09 | High |

The seasonal pattern is clear and strong: a summer dip (July -17.5% vs November), followed by a strong holiday-season peak in November-December. This pattern repeats consistently across all four years and must be explicitly controlled in the MMM.

![Seasonality and Spend Mix](figures/07_seasonality_spend_mix.png)

---

## 7. Zero-Inflation Analysis

Offline media channels exhibit extreme zero-inflation:

| Channel | Zero Weeks | Zero % | Active Weeks | Non-Zero Mean |
|---------|-----------|--------|--------------|--------------|
| TV | 125 | 65.1% | 67 | 0.782 |
| Radio | 135 | 70.3% | 57 | 0.779 |
| OOH | 130 | 67.7% | 62 | 0.760 |

### Implications

1. **Standard OLS regression** treats these zeros as genuine zero-spend observations. This is correct, but the bimodal distribution (spike at zero + continuous distribution when active) means linear adstock assumptions may not hold well.

2. **Correlation suppression**: The high zero ratio artificially dampens the correlation of offline channels with y. The true relationship *during active flight weeks* may be substantially stronger than the raw Pearson r of 0.06-0.16 suggests.

3. **Adstock behavior**: When TV or Radio goes dark for 30+ weeks, any adstock effect should decay to zero before the next flight begins. The gap periods provide useful identification — the model can observe sales during purely digital weeks vs. mixed digital+offline weeks.

4. **Recommended treatment**: Add binary "on-air" indicators (e.g., `TV_active = 1 if TV > 0`) alongside the spend variable. This separates the "Is TV active this week?" decision from "How much was spent on TV?"

![Events, Quality, and Mix](figures/08_events_quality_mix.png)

---

## 8. Events and Holidays

### Event Indicators

| Variable | Occurrences | Frequency | Correlation with y |
|----------|------------|-----------|-------------------|
| event_1 | 1 | 0.5% | -0.040 |
| event_2 | 1 | 0.5% | +0.177 |
| event_3 | 1 | 0.5% | +0.048 |

Each event fires only once across 192 weeks. With n=1 per event, there is zero statistical power to estimate their effect. Any coefficient fitted to these variables will be entirely driven by the single observation and will be unstable. These should be removed or consolidated.

### Holiday Indicators

| Holiday | Occurrences | Correlation with y | Notes |
|---------|------------|-------------------|-------|
| New Year's Day | 4 | -0.010 | Negligible |
| Independence Day | 4 | -0.136 | Slight negative (summer dip) |
| Labor Day | 3 | -0.033 | Negligible |
| Veterans Day | 3 | +0.239 | Positive (Q4 seasonal) |
| Thanksgiving | 3 | +0.208 | Positive (Q4 peak) |
| Christmas Day | 3 | +0.086 | Slight positive |

Veterans Day and Thanksgiving show the strongest positive correlations with y, but this is likely confounded with the strong Q4 seasonal effect — they occur in November, which is the peak month. When seasonality is controlled, these effects may diminish substantially.

---

## 9. Key Findings Summary

### Critical Issues (must fix before modeling)

1. **Facebook-Youtube Extreme Multicollinearity (VIF: 68.9 / 80.1, r=0.972)**
   Standard regression cannot disentangle these two channels. Any individual coefficient estimate will be unreliable. This is the single most important modeling obstacle in this dataset.

2. **Negative Spend Values (Facebook: 8 observations, Youtube: 4 observations)**
   Mathematically impossible for media spend. All negatives cluster in July-August, suggesting a preprocessing artifact. Must be investigated and corrected before modeling.

### High-Priority Issues

3. **Severe Zero-Inflation in Offline Channels (TV: 65%, Radio: 70%, OOH: 68%)**
   Two-thirds of offline spend weeks are zero. This is not a data error — it reflects real flighting strategy — but it requires explicit modeling treatment.

4. **Strong Seasonality (Q4: +16%, Q3: -14% vs overall mean)**
   This ~30-percentage-point swing between peak and trough quarters is large enough to substantially confound media attribution if not controlled.

5. **High Autocorrelation in y (lag-1: r=0.760)**
   This indicates either carryover effects or baseline inertia. Both must be modeled explicitly; ignoring them will produce biased media coefficient estimates.

### Informational Observations

6. **Digital dominates spend mix**: Digital channels represent ~92% of total spend by index. TikTok alone is 30%.

7. **y is normally distributed**: Favorable for Gaussian likelihood models; no log-transform of y required.

8. **No missing data**: Complete dataset — no imputation needed.

9. **Event variables are statistically unusable**: Each fires once; no power to estimate.

10. **Year-over-year growth trend**: +15% from 2021 to 2023, indicating underlying business growth that should be separated from media-driven effects.

---

## 10. Recommendations

### Priority 1 — Data Correction (Pre-modeling)
Investigate the 12 negative spend values in Facebook and Youtube. These cluster in July-August each year, suggesting an issue with seasonal adjustment or normalization in the data pipeline. Clip to zero as a minimum fix, but trace and resolve the root cause to ensure data integrity.

### Priority 2 — Address Multicollinearity (Modeling Design)
Facebook and Youtube cannot both be free parameters in a standard regression. Recommended approaches (in order of preference):
- **Bayesian MMM with informative priors**: Constrain coefficients using prior business knowledge of channel ROI. This is the most principled solution.
- **Composite channel**: Combine Facebook + Youtube into a single "Meta/Video" channel if they represent the same media buy or agency portfolio.
- **Regularization**: Ridge or Lasso regression will shrink collinear coefficients, but attribution interpretation becomes unclear.

### Priority 3 — Offline Channel Treatment (Modeling Design)
For TV, Radio, and OOH:
- Add binary "flight active" indicators alongside spend values
- Apply Weibull or geometric adstock with longer half-lives (TV: ~4 weeks, Radio: ~2 weeks)
- Consider modeling spend intensity separately from on/off decision (hurdle model)

### Priority 4 — Seasonality Decomposition (Preprocessing)
Explicitly control for seasonality before or during modeling:
- Include month or quarter fixed effects as dummy variables
- Or use a Fourier series with 2-4 harmonics for a smooth annual cycle
- Year fixed effects or a linear trend term to capture the 2021-2023 growth

### Priority 5 — Adstock Transformations (Preprocessing)
Apply adstock transformations to all media channels before modeling. The lag-1 autocorrelation of 0.76 strongly suggests carryover effects. Use:
- Geometric adstock for digital channels (shorter decay, 1-2 week half-life)
- Weibull adstock for TV/Radio/OOH (delayed peak + longer tail, 3-6 week half-life)

### Priority 6 — Event Variable Handling (Preprocessing)
Remove event_1, event_2, event_3 from the model unless domain knowledge confirms they represent distinct, estimable phenomena. Single-occurrence indicators have zero statistical power. If kept, combine into one generic `event_occurred` flag.

### Priority 7 — Model Architecture
Given the combination of issues identified:
- Multicollinearity → needs regularization or priors
- Zero-inflation → needs adstock + flight indicators
- Seasonality → needs controls
- Autocorrelation → needs carryover model
- Uncertainty quantification needed → Bayesian framework

**Recommended tooling**: PyMC-Marketing (open-source Bayesian MMM) or Google Meridian (2024). Both handle adstock, seasonality, and prior-constrained coefficients natively.

### Priority 8 — Data Collection
Complete 2024 data collection through December to enable a full-year 2024 analysis and avoid truncation bias in annual attribution estimates.

---

## Figures Reference

| Figure | File | Description |
|--------|------|-------------|
| 01 | `figures/01_target_overview.png` | y time series, distribution, monthly seasonality |
| 02 | `figures/02_correlations.png` | Channel correlations with y + media correlation matrix |
| 03 | `figures/03_media_time_series.png` | All 8 media channels — weekly time series |
| 04 | `figures/04_scatter_media_vs_y.png` | Scatter plots: each channel vs y with trend lines |
| 05 | `figures/05_media_distributions.png` | Histograms + zero-inflation analysis per channel |
| 06 | `figures/06_vif_multicollinearity.png` | VIF bar chart + Facebook vs Youtube scatter |
| 07 | `figures/07_seasonality_spend_mix.png` | Year-month heatmap, quarterly trends, digital vs offline |
| 08 | `figures/08_events_quality_mix.png` | Holiday effects, events on timeline, data quality, spend share |
| 09 | `figures/09_normality_autocorr_yoy.png` | Q-Q plot, autocorrelation function, year-over-year comparison |

---

*End of EDA Report*
*Generated by Claude Sonnet 4.6 EDA Agent — 2026-02-23*
