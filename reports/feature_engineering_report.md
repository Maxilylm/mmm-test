# Feature Engineering Report — Media Mix Modeling

## Data Assessment

- **Problem type**: Regression (weekly sales/revenue prediction)
- **Target**: `y` — continuous, range 7.15–16.15, mean 11.08, std 1.70
- **Granularity**: 192 weekly rows, 2021-01-02 through 2024-08-31 (3.7 years)
- **Domain**: Media Mix Modeling — attributing sales to paid media investment across channels

## Key Data Findings

### Media Channel Structure — Two Distinct Groups

- **Always-on digital** (Facebook, Instagram, TikTok, Twitter, Youtube): spend every week, no zero weeks. Facebook (r=0.816) and Youtube (r=0.805) are the strongest predictors, but they are almost perfectly collinear (r=0.97), meaning only one can carry an independent coefficient without severe multicollinearity.
- **Pulsed offline** (TV, Radio, OOH): 65–70% of weeks have zero spend. Raw correlation with y is low (0.06–0.16), but active weeks do show higher average y (delta 0.22–0.56). These channels likely work through accumulation — their signal is in the adstock, not the raw weekly value.

### Negative Values in Facebook and Youtube

8 and 4 weeks respectively with slightly negative values (min ~-0.14). Almost certainly normalized/scaled spend values that crossed zero due to standardization. Must be clipped to 0 before any adstock or saturation transformation.

### Saturation Evidence

Clear diminishing returns visible in quartile analysis:
- **Instagram** Q2-Q4 increments: 1.30 → 0.73 → 0.39 (strong saturation)
- **TikTok** Q2-Q4 increments: 1.64 → 0.10 (very strong saturation)
- Facebook and Youtube show less concavity, suggesting Hill saturation with a higher slope parameter

### Lag / Carry-Over Evidence

- **Facebook**: lag correlations decay slowly (lag0=0.82, lag1=0.72, lag2=0.67, lag3=0.61) — strong carry-over lasting 3–4 weeks
- **Youtube**: similar pattern (lag0=0.81, lag3=0.57)
- **TikTok**: decays very fast (lag0=0.37, lag2=0.07) — short memory channel
- **TV/Radio/OOH**: near-zero lag correlations (expected for pulsed channels)

### Seasonality

- Q4 dramatically higher (mean 12.81 vs Q3 mean 9.54 — gap of 3.3 units, ~30% of mean y)
- November is peak month (mean 13.82), July is trough (9.14)
- Positive linear trend of +0.009 units/week (~+0.47 units/year)

### Events

event_1, event_2, event_3 each appear only once in 192 rows. Too sparse to be reliable features without prior knowledge. Combined into a single `any_event` flag.

## Feature Engineering Plan

| Feature Name | Source Columns | Transformation | Rationale |
|---|---|---|---|
| `{ch}_adstock` | Each media channel | Geometric decay (channel-specific rate) | Carry-over effect |
| `{ch}_sat` | Each adstock output | Hill function (S-curve saturation) | Diminishing returns |
| `trend` | date | Week index / total weeks | Secular growth trend |
| `month_sin`, `month_cos` | date | sin/cos(2*pi*month/12) | Cyclical monthly seasonality |
| `week_sin`, `week_cos` | date | sin/cos(2*pi*week/52) | Fine-grained seasonality |
| `is_q4` | date | quarter == 4 flag | Q4 premium |
| `is_summer` | date | months 6,7,8 flag | Summer trough |
| `digital_total_sat` | Facebook, Youtube (saturated) | Sum | Handles FB/YT collinearity (r=0.97) |
| `social_mid_sat` | Instagram, Twitter (saturated) | Sum | Bundled mid-tier digital |
| `offline_total_sat` | TV, Radio, OOH (saturated) | Sum | Combined offline presence |
| `fb_tiktok_interaction` | Facebook_sat * TikTok_sat | Product | Cross-channel synergy |
| `tv_digital_interaction` | TV_sat * digital_total_sat | Product | Offline-online halo effect |
| `Thanksgiving_flag` | Thanksgiving | Binary | High-impact Q4 holiday |
| `Veterans_Day_flag` | Veterans_Day | Binary | High-impact Q4 holiday |
| `minor_holiday` | New Year's, Labor Day, Christmas | Max | Parsimonious minor holiday signal |
| `independence_day_flag` | Independence_Day | Binary | Summer confound control |
| `thanksgiving_lead1/lag1` | Thanksgiving shifted | Shift ±1 | Shopping window |
| `any_event` | event_1, event_2, event_3 | Max | Single event flag |

## Adstock Parameters

Calibrated from lag-correlation half-life analysis:

| Channel | Decay Rate | Rationale |
|---------|-----------|-----------|
| Facebook | 0.60 | Slow decay, corr still 0.67 at lag2 |
| Youtube | 0.60 | Similar to Facebook |
| Instagram | 0.50 | Moderate decay |
| Twitter | 0.50 | Moderate decay |
| TikTok | 0.30 | Fast decay, lag2 corr drops to 0.07 |
| TV | 0.50 | Pulsed, moderate build |
| Radio | 0.45 | Pulsed, slightly faster |
| OOH | 0.40 | Pulsed, moderate |

## Hill Saturation Parameters

| Channel | Alpha (shape) | Gamma (half-sat) | Rationale |
|---------|--------------|-------------------|-----------|
| Facebook | 2.0 | 0.7 | Moderate saturation |
| Instagram | 2.5 | 1.2 | Strong saturation in quartile analysis |
| TikTok | 3.0 | 1.5 | Very strong saturation (Q2-Q4 collapse) |
| Twitter | 2.0 | 1.3 | Moderate |
| Youtube | 2.0 | 0.7 | Moderate, similar to Facebook |
| TV | 1.5 | 0.5 | Gentle S-curve (pulsed) |
| Radio | 1.5 | 0.4 | Gentle (pulsed) |
| OOH | 1.5 | 0.4 | Gentle (pulsed) |

## Leakage Audit

**Cleared (no leakage risk):**
- All adstock/saturation features use only current and past spend
- Time features derived purely from calendar date
- Holiday flags are pre-published calendar events
- Lag features use `.shift(lag)` with strictly positive lags

**Features requiring caution:**

| Feature | Risk | Recommendation |
|---|---|---|
| `any_event` | event_2 (2022-11-12) shows y=15.24, highest week; possible overfit to single point | Monitor coefficient size |
| Holiday flags | Veterans_Day (n=3), Thanksgiving (n=3) — near-zero degrees of freedom | Use strong regularization |
| `independence_day_flag` | Negative raw correlation is a media confound, not causal | Include but ensure media controls are present |
| Raw Facebook + Youtube | r=0.97 collinearity; unstable individual coefficients | Use `digital_total_sat` composite instead |

## Features Dropped

| Feature | Reason |
|---|---|
| `Facebook_sat` (individual) | Collinear with Youtube (r=0.97); use composite |
| `Youtube_sat` (individual) | Same as above |
| All raw `_adstock` columns | Intermediate outputs; only `_sat` columns enter model |
| `trend_sq` | No evidence of accelerating growth |
| `year_index` | Redundant with `trend` |
| Individual event_1/2/3 | Only 1 occurrence each; replaced by `any_event` |

## Final Feature Set (20 features)

```
Media (6):        digital_total_sat, social_mid_sat, TikTok_sat,
                  offline_total_sat, fb_tiktok_interaction, tv_digital_interaction

Trend/Season (7): trend, month_sin, month_cos, week_sin, week_cos, is_q4, is_summer

Holidays (7):     Thanksgiving_flag, Veterans_Day_flag, minor_holiday,
                  independence_day_flag, thanksgiving_lead1, thanksgiving_lag1, any_event
```
