"""
Media Mix Modeling - Data Processing Pipeline

Transforms raw weekly media spend data into model-ready features using
MMM-standard transformations: adstock (carry-over), Hill saturation
(diminishing returns), trend/seasonality, and holiday engineering.

Pipeline order: clip negatives → adstock → saturation → time features →
interactions → holidays → feature selection.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple


# ============================================================
# CONSTANTS
# ============================================================
MEDIA_CHANNELS = [
    'Facebook', 'Instagram', 'TikTok', 'Twitter', 'Youtube',
    'TV', 'Radio', 'OOH'
]

DIGITAL_CHANNELS = ['Facebook', 'Instagram', 'TikTok', 'Twitter', 'Youtube']
OFFLINE_CHANNELS = ['TV', 'Radio', 'OOH']

HOLIDAY_COLS = [
    "New_Year's_Day", 'Independence_Day', 'Labor_Day',
    'Veterans_Day', 'Thanksgiving', 'Christmas_Day'
]
EVENT_COLS = ['event_1', 'event_2', 'event_3']

# Channel-specific adstock decay rates
# Calibrated from lag-correlation analysis:
#   Facebook/Youtube: slow decay (lag3 corr ~0.6) → 0.60
#   Instagram/Twitter: moderate → 0.50
#   TikTok: fast decay (lag2 corr ~0.07) → 0.30
#   TV/Radio/OOH: pulsed offline, moderate build → 0.40-0.50
DEFAULT_ADSTOCK_DECAY = {
    'Facebook':  0.60,
    'Instagram': 0.50,
    'TikTok':    0.30,
    'Twitter':   0.50,
    'Youtube':   0.60,
    'TV':        0.50,
    'Radio':     0.45,
    'OOH':       0.40,
}

# Hill saturation parameters: alpha=shape, gamma=half-saturation
# alpha > 1 → S-curve; gamma ≈ median adstocked spend
DEFAULT_HILL_PARAMS = {
    'Facebook':  {'alpha': 2.0, 'gamma': 0.7},
    'Instagram': {'alpha': 2.5, 'gamma': 1.2},
    'TikTok':    {'alpha': 3.0, 'gamma': 1.5},
    'Twitter':   {'alpha': 2.0, 'gamma': 1.3},
    'Youtube':   {'alpha': 2.0, 'gamma': 0.7},
    'TV':        {'alpha': 1.5, 'gamma': 0.5},
    'Radio':     {'alpha': 1.5, 'gamma': 0.4},
    'OOH':       {'alpha': 1.5, 'gamma': 0.4},
}

# Final recommended features for model training
RECOMMENDED_FEATURES = [
    # Media (saturated adstock)
    'digital_total_sat',      # Facebook + Youtube combined
    'social_mid_sat',         # Instagram + Twitter combined
    'TikTok_sat',             # Independent digital channel
    'offline_total_sat',      # TV + Radio + OOH combined
    # Interactions
    'fb_tiktok_interaction',  # Brand x performance synergy
    'tv_digital_interaction', # Offline-online halo
    # Trend & Seasonality
    'trend',
    'month_sin', 'month_cos',
    'week_sin', 'week_cos',
    'is_q4', 'is_summer',
    # Holidays & Events
    'Thanksgiving_flag', 'Veterans_Day_flag',
    'minor_holiday', 'independence_day_flag',
    'thanksgiving_lead1', 'thanksgiving_lag1',
    'any_event',
]


# ============================================================
# ADSTOCK TRANSFORMATION
# ============================================================
def geometric_adstock(series: pd.Series, decay: float) -> pd.Series:
    """Apply geometric adstock: adstock[t] = x[t] + decay * adstock[t-1]."""
    values = series.values.copy().astype(float)
    adstocked = np.zeros_like(values)
    adstocked[0] = values[0]
    for t in range(1, len(values)):
        adstocked[t] = values[t] + decay * adstocked[t - 1]
    return pd.Series(adstocked, index=series.index, name=series.name)


# ============================================================
# HILL SATURATION
# ============================================================
def hill_saturation(series: pd.Series, alpha: float, gamma: float) -> pd.Series:
    """Apply Hill function: x^alpha / (x^alpha + gamma^alpha)."""
    x = np.clip(series.values.astype(float), 0, None)
    saturated = x ** alpha / (x ** alpha + gamma ** alpha + 1e-10)
    return pd.Series(saturated, index=series.index, name=series.name)


# ============================================================
# FEATURE ENGINEERING STEPS
# ============================================================
def clip_negative_spend(df: pd.DataFrame) -> pd.DataFrame:
    """Clip negative media spend values to zero (artifacts of upstream normalization)."""
    df = df.copy()
    for ch in MEDIA_CHANNELS:
        if ch in df.columns:
            df[ch] = df[ch].clip(lower=0.0)
    return df


def apply_adstock(df: pd.DataFrame,
                  decay_rates: Dict[str, float] = None) -> pd.DataFrame:
    """Apply geometric adstock to all media channels."""
    if decay_rates is None:
        decay_rates = DEFAULT_ADSTOCK_DECAY
    df = df.copy()
    for ch in MEDIA_CHANNELS:
        if ch in df.columns:
            df[f'{ch}_adstock'] = geometric_adstock(df[ch], decay_rates[ch])
    return df


def apply_saturation(df: pd.DataFrame,
                     hill_params: Dict[str, dict] = None) -> pd.DataFrame:
    """Apply Hill saturation to adstocked media columns."""
    if hill_params is None:
        hill_params = DEFAULT_HILL_PARAMS
    df = df.copy()
    for ch in MEDIA_CHANNELS:
        adstock_col = f'{ch}_adstock'
        if adstock_col in df.columns:
            params = hill_params.get(ch, {'alpha': 2.0, 'gamma': 1.0})
            df[f'{ch}_sat'] = hill_saturation(
                df[adstock_col], alpha=params['alpha'], gamma=params['gamma']
            )
    return df


def create_time_features(df: pd.DataFrame, date_col: str = 'date') -> pd.DataFrame:
    """Create trend, seasonality, and calendar features."""
    df = df.copy()
    dates = pd.to_datetime(df[date_col])
    n = len(df)

    df['trend'] = np.arange(n) / max(n - 1, 1)

    month = dates.dt.month
    df['month_sin'] = np.sin(2 * np.pi * month / 12)
    df['month_cos'] = np.cos(2 * np.pi * month / 12)

    week = dates.dt.isocalendar().week.astype(int)
    df['week_sin'] = np.sin(2 * np.pi * week / 52)
    df['week_cos'] = np.cos(2 * np.pi * week / 52)

    df['is_q4'] = (dates.dt.quarter == 4).astype(int)
    df['is_summer'] = dates.dt.month.isin([6, 7, 8]).astype(int)

    return df


def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create cross-channel interaction and composite features."""
    df = df.copy()

    # Combine collinear channels (FB/YT r=0.97)
    if 'Facebook_sat' in df.columns and 'Youtube_sat' in df.columns:
        df['digital_total_sat'] = df['Facebook_sat'] + df['Youtube_sat']

    if 'Instagram_sat' in df.columns and 'Twitter_sat' in df.columns:
        df['social_mid_sat'] = df['Instagram_sat'] + df['Twitter_sat']

    if all(f'{ch}_sat' in df.columns for ch in OFFLINE_CHANNELS):
        df['offline_total_sat'] = sum(df[f'{ch}_sat'] for ch in OFFLINE_CHANNELS)

    # Synergy interactions
    if 'Facebook_sat' in df.columns and 'TikTok_sat' in df.columns:
        df['fb_tiktok_interaction'] = df['Facebook_sat'] * df['TikTok_sat']

    if 'TV_sat' in df.columns and 'digital_total_sat' in df.columns:
        df['tv_digital_interaction'] = df['TV_sat'] * df['digital_total_sat']

    return df


def create_holiday_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer holiday and event indicator features."""
    df = df.copy()

    # High-impact Q4 holidays
    for h in ['Thanksgiving', 'Veterans_Day']:
        if h in df.columns:
            df[f'{h}_flag'] = df[h].astype(int)

    # Minor holidays composite
    minor = [c for c in ["New_Year's_Day", 'Labor_Day', 'Christmas_Day']
             if c in df.columns]
    if minor:
        df['minor_holiday'] = df[minor].max(axis=1).astype(int)

    if 'Independence_Day' in df.columns:
        df['independence_day_flag'] = df['Independence_Day'].astype(int)

    # Thanksgiving shopping window
    if 'Thanksgiving' in df.columns:
        df['thanksgiving_lead1'] = df['Thanksgiving'].shift(-1).fillna(0).astype(int)
        df['thanksgiving_lag1'] = df['Thanksgiving'].shift(1).fillna(0).astype(int)

    # Combined event flag (each event has only 1-2 occurrences)
    event_present = [c for c in EVENT_COLS if c in df.columns]
    if event_present:
        df['any_event'] = df[event_present].max(axis=1).astype(int)

    return df


# ============================================================
# MASTER PIPELINE
# ============================================================
def build_features(df: pd.DataFrame,
                   date_col: str = 'date',
                   adstock_decay: Dict[str, float] = None,
                   hill_params: Dict[str, dict] = None) -> Tuple[pd.DataFrame, List[str]]:
    """
    Full MMM feature engineering pipeline.

    Returns:
        (processed_df, feature_names) where feature_names is the recommended
        list of model-ready columns.
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)

    df = clip_negative_spend(df)
    df = apply_adstock(df, adstock_decay)
    df = apply_saturation(df, hill_params)
    df = create_time_features(df, date_col)
    df = create_interaction_features(df)
    df = create_holiday_features(df)

    features = [f for f in RECOMMENDED_FEATURES if f in df.columns]
    return df, features


def time_based_split(df: pd.DataFrame,
                     train_ratio: float = 0.75,
                     val_ratio: float = 0.125) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Chronological train/validation/test split.
    Data must already be sorted by date.
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()

    return train, val, test
