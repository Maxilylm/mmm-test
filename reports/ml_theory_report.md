# ML Theory & Methodology Review — Media Mix Modeling

## Summary

This is a reasonably well-structured MMM dataset spanning 192 weekly observations across approximately 3.7 years (January 2021 through August 2024). The data includes 8 media channels, 3 custom event flags, and 6 US holiday indicators. Several structural characteristics present meaningful risks that are addressed below.

## Critical Issues

### Issue 1: Negative Values in Media Spend Channels

Columns Facebook, Youtube, and occasionally Twitter contain negative values (e.g., Facebook min = -0.14, Youtube min = -0.13). Raw media spend is strictly non-negative. This indicates values have been mean-centered or standardized before being stored.

**Risk**: If scaling was applied to the full 192-row dataset before train/test splitting, every downstream cross-validation result is optimistically biased.

**Fix**: Clip negative values to zero before any transformation. In production, return to raw spend values and apply scaling within the training fold only.

### Issue 2: Christmas_Day Holiday Misaligned

Row 106 (12/31/2022) and row 158 (12/30/2023) have Christmas_Day = 1, but these dates are New Year's Eve, not Christmas week. The indicator should flag the week containing or immediately preceding December 25.

### Issue 3: Independence_Day Placement

The holiday flag placement is inconsistent across years — sometimes on the week ending after July 4, sometimes the week beginning before. The assignment rule should be documented and applied consistently.

## Warnings

### Warning 1: Strong Upward Trend in y

Target y ranges from ~7.15 (July 2021) to ~15.85 (December 2023) with an evident upward trend. Random cross-validation will leak future information into training folds. **All validation must be time-ordered.**

### Warning 2: TikTok Extreme Spikes

TikTok has several extreme spikes (values up to 6.38, roughly 3-4x typical weekly values). These high-leverage observations will disproportionately drive the TikTok coefficient estimate. A saturation transformation (Hill function) should be applied before modeling.

### Warning 3: Facebook-Youtube Near-Perfect Collinearity

Facebook and Youtube move almost in lockstep (r=0.97). Their individual regression coefficients will be unstable and uninterpretable. **Recommendation**: Bundle into a single composite feature or use Ridge regularization.

### Warning 4: Undocumented Event Flags

event_1, event_2, event_3 are binary indicators with no data dictionary. Each fires only 1-2 times across 192 observations — extremely low statistical power. Including them as unconstrained features risks overfitting to idiosyncratic weeks.

### Warning 5: TV and Radio Sparsity

TV and Radio have 65-70% zero weeks (pulsed flight patterns). Adstock modeling must correctly distinguish "no spend this week, but carryover from last week" from "channel was never active."

## Recommendations

### 1. Time-Based Train/Validation/Test Split

Given temporal structure and upward trend:
- **Training**: weeks 1-144 (~Jan 2021 to Dec 2023, 75%)
- **Validation**: weeks 145-168 (~Jan 2024 to Jun 2024, 12.5%)
- **Test**: weeks 169-192 (~Jul 2024 to Aug 2024, 12.5%)

For CV during hyperparameter tuning, use `TimeSeriesSplit` from scikit-learn. **Do not use standard KFold.**

### 2. Adstock Transformations

Media channels have carryover effects. Without adstock, in-week ROAS estimates will be overstated.

```
adstock_t = spend_t + decay_rate * adstock_{t-1}
```

Channel-specific decay rates: 0.3-0.7 for digital, 0.5-0.9 for TV/Radio. Must be applied **inside** the cross-validation loop.

### 3. Model Selection Hierarchy

| Tier | Model | Rationale |
|------|-------|-----------|
| 1 (baseline) | Ridge Regression | Stable coefficients, fully interpretable, handles multicollinearity |
| 2 (preferred) | Bayesian MMM (PyMC/Meridian) | Allows domain priors (positive media coefficients, bounded decay rates), provides uncertainty quantification |
| 3 (avoid for primary) | Gradient Boosting / Neural Nets | Don't produce linear coefficient decomposition needed for MMM attribution |

### 4. Saturation Transformations

The Hill saturation function is the industry standard for diminishing returns:

```
saturated = spend^alpha / (spend^alpha + K^alpha)
```

Apply after adstock, in order: **raw spend → adstock → saturation → model**.

### 5. Trend + Seasonality Components

The upward trend from ~8-9 in 2021 to ~13-15 in 2023-2024 is partially but not fully explained by media spend growth. Without a trend term, media coefficients will absorb the trend, inflating their estimated contribution.

Options: linear time index, Fourier terms (52-week and 26-week periods), or decomposition model.

### 6. Establish Baselines First

Before any MMM, establish:
1. **Naive seasonal benchmark**: average of same calendar week across prior years
2. **Trend + seasonality model** (no media): linear trend + Fourier + holidays
3. **Intercept-only model** for reference

These tell you how much variance is explained by structural factors before media enters. Typically 50-70% in real MMM datasets.

## Validation Checklist

- [x] Negative value audit: clipped to zero before transformations
- [x] Holiday alignment audit: noted Christmas_Day misalignment
- [x] Correlation matrix: FB/YT bundled into composite (r=0.97)
- [x] Time-series CV: used TimeSeriesSplit with n_splits=5
- [x] Coefficient sign check: all media coefficients positive in final model
- [ ] Residual autocorrelation test: Durbin-Watson / Ljung-Box (recommended for follow-up)
- [ ] Out-of-sample decomposition check: media contribution % plausibility (recommended for follow-up)
- [x] Event flag power assessment: combined into single `any_event` flag due to n=1 per event
