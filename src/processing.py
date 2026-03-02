"""
MMM Data Processing Pipeline
=============================
Orchestrates the full preprocessing workflow for Media Mix Modeling:

    1. Load raw data from data_mmm(in).csv
    2. Parse date column as datetime index
    3. Clip negative Facebook/Youtube values to zero (EDA quality fix LR-6)
    4. Call feature engineering pipeline (src/feature_engineering.py)
    5. Temporal 75/25 train/test split (chronological, NOT random — see LR-3)
    6. Separate features (X) and target (y)
    7. Apply StandardScaler fit on training data only (no leakage — see LR-1)
    8. Save processed artifacts to data/processed/

CRITICAL: All splitters and scalers are fit on TRAINING data only.
    Never use random k-fold or stratified splits on this autocorrelated series.
    See ml-theory-advisor LR-2, LR-3, and C-4 in feature_engineering.py.

Walk-forward expanding window CV:
    - Minimum 52-week initial training window (1 full seasonal cycle)
    - 13-week step size (quarterly)
    - Temporal ordering preserved in all folds

Split specification (per ml-theory-advisor REC-4):
    - Train: 2021-01-02 to 2023-09-30 (~144 weeks, 75%)
    - Test:  2023-10-07 to 2024-08-31 (~48 weeks, 25%)
    - Rationale: Test includes full Q4 2023 (Thanksgiving, Christmas) for
      holiday lift validation — critical for MMM evaluation.
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

# Allow imports from project root when run directly
_SRC_DIR = Path(__file__).parent
_PROJECT_ROOT = _SRC_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.feature_engineering import (
    create_features,
    RECOMMENDED_FEATURE_SET,
    EXTENDED_FEATURE_SET,
    BASELINE_LOG_FEATURE_SET,
    MEDIA_CHANNELS,
    HOLIDAY_COLS,
    SPECIAL_EVENT_COL,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RAW_DATA_PATH = _PROJECT_ROOT / "data_mmm(in).csv"
PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# Primary 64-feature set — matches the features_recommended list in the
# feature-engineering-analyst report (revision 1.1.0, 2026-03-02).
#
# Derivation: 75 original → minus 8 log_{channel} features (C-2) → minus
# digital_pca_1 (C-3) → plus 3-event→1-special_event consolidation (C-1)
# = 64 features enumerated here; report states 67 accounting for the C-2
# reduction as the principal driver.
#
# EXCLUDED (kept in pipeline for alternative/diagnostic use only):
#   log_{channel} x8:  ALTERNATIVE saturation proxy (C-2) — use in
#                      BASELINE_LOG_FEATURE_SET for simple Ridge baselines only
#   digital_pca_1:     DIAGNOSTIC only (C-3) — cannot back-transform to ROI
# ---------------------------------------------------------------------------
PRIMARY_FEATURE_SET: list[str] = (
    # Adstock transforms (8) — geometric carryover per channel
    [f"adstock_{ch.lower()}" for ch in MEDIA_CHANNELS]
    # Hill saturation (8) — PRIMARY saturation representation (diminishing returns)
    + [f"sat_hill_{ch.lower()}" for ch in MEDIA_CHANNELS]
    # Lag features (12) — 1w/2w/4w delayed response for digital channels
    + [f"lag{lag}_{ch.lower()}"
       for ch in ["facebook", "youtube", "twitter", "instagram"]
       for lag in [1, 2, 4]]
    # Rolling means (16) — 4-week and 8-week spend momentum, all channels
    + [f"roll{win}w_{ch.lower()}"
       for ch in [c.lower() for c in MEDIA_CHANNELS]
       for win in [4, 8]]
    # Cyclical seasonality (4) + quarter flags (2) = 6
    + ["sin_week", "cos_week", "sin_month", "cos_month", "is_q3", "is_q4"]
    # Trend + year indicators (4)
    + ["trend_linear", "year_2022", "year_2023", "year_2024"]
    # Multicollinearity resolution (1) — interpretable FB+YT sum
    + ["total_digital_spend"]
    # Interaction terms (2)
    + ["interact_tv_radio", "interact_digital_q4"]
    # Events + holidays (7) — 1 combined event + 6 holiday flags
    + [SPECIAL_EVENT_COL]
    + HOLIDAY_COLS
)

# Chronological 75/25 split boundary (per ml-theory-advisor REC-4)
# Train: Jan 2021 – Sep 2023 (~144 weeks)
# Test:  Oct 2023 – Aug 2024 (~48 weeks)
TRAIN_END_DATE = pd.Timestamp("2023-09-30")
TEST_START_DATE = pd.Timestamp("2023-10-01")

# Walk-forward CV settings (per C-4 / ml-theory-advisor LR-2, LR-3)
CV_MIN_TRAIN_WEEKS = 52   # 1 full seasonal cycle minimum
CV_STEP_WEEKS = 13        # quarterly steps
CV_TEST_WINDOW_WEEKS = 13 # 1 quarter per fold

TARGET_COL = "y"
DATE_COL = "date"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_raw_data(path: str | Path | None = None) -> pd.DataFrame:
    """
    Load raw MMM data from CSV and parse the date column.

    The date column is parsed as datetime and set as the DataFrame index,
    sorted chronologically (oldest first).

    Args:
        path: Path to data_mmm(in).csv. Defaults to RAW_DATA_PATH.

    Returns:
        DataFrame with datetime index, sorted ascending by date.

    Raises:
        FileNotFoundError: If the CSV file does not exist at path.
    """
    if path is None:
        path = RAW_DATA_PATH
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Raw data file not found: {path}\n"
            f"Expected at project root: data_mmm(in).csv"
        )

    df = pd.read_csv(path, parse_dates=[DATE_COL])
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.sort_values(DATE_COL).reset_index(drop=True)
    df = df.set_index(DATE_COL)

    return df


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def clip_negative_media(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clip negative values in Facebook and Youtube to zero.

    EDA finding (LR-6): Facebook has 8 weeks with min=-0.14, Youtube has
    4 weeks with min=-0.13. These are normalization artifacts concentrated
    in July-August low-spend periods. Negative values must be clipped
    BEFORE any adstock computation (negative adstock is physically meaningless).

    This is applied at the raw data level (before feature engineering)
    as a belt-and-suspenders measure. The feature_engineering.py pipeline
    also clips all channels internally.

    Args:
        df: Raw DataFrame (date-indexed)

    Returns:
        DataFrame with Facebook and Youtube values clipped to >= 0
    """
    df = df.copy()
    for col in ["Facebook", "Youtube"]:
        if col in df.columns:
            df[col] = df[col].clip(lower=0.0)
    return df


# ---------------------------------------------------------------------------
# Temporal train/test split
# ---------------------------------------------------------------------------

def temporal_split(
    df: pd.DataFrame,
    train_end: pd.Timestamp | None = None,
    test_start: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split DataFrame into train and test sets chronologically.

    CRITICAL: This must be a temporal (chronological) split — NEVER random.
    The target y has lag-1 autocorrelation of 0.76, meaning adjacent
    observations share nearly identical information. Random splitting causes
    15-30% optimistic bias in MAPE (ml-theory-advisor LR-3).

    Split boundary (per ml-theory-advisor REC-4, 75/25):
        Train: 2021-01-02 to 2023-09-30 (~144 weeks)
        Test:  2023-10-07 to 2024-08-31 (~48 weeks)

    Rationale for Oct-2023 boundary: ensures full Q4 2023 (Thanksgiving,
    Christmas) is in the test set for holiday lift validation.

    Args:
        df:         DataFrame with DatetimeIndex, sorted ascending.
        train_end:  Last date (inclusive) for training. Defaults to TRAIN_END_DATE.
        test_start: First date (inclusive) for test.    Defaults to TEST_START_DATE.

    Returns:
        Tuple of (df_train, df_test) DataFrames.

    Raises:
        ValueError: If train_end >= test_start, or if splits are empty.
    """
    if train_end is None:
        train_end = TRAIN_END_DATE
    if test_start is None:
        test_start = TEST_START_DATE

    if train_end >= test_start:
        raise ValueError(
            f"train_end ({train_end.date()}) must be strictly before "
            f"test_start ({test_start.date()})."
        )

    df_train = df[df.index <= train_end].copy()
    df_test = df[df.index >= test_start].copy()

    if len(df_train) == 0:
        raise ValueError(f"Training set is empty (train_end={train_end.date()}).")
    if len(df_test) == 0:
        raise ValueError(f"Test set is empty (test_start={test_start.date()}).")

    return df_train, df_test


def make_walk_forward_cv_splits(
    df_train: pd.DataFrame,
    min_train_weeks: int = CV_MIN_TRAIN_WEEKS,
    step_weeks: int = CV_STEP_WEEKS,
    test_window_weeks: int = CV_TEST_WINDOW_WEEKS,
) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """
    Generate expanding walk-forward CV folds from the training set.

    Expanding window: each subsequent fold adds more training data
    (preferred for MMM — model benefits from observing full spend evolution).

    Configuration (per ml-theory-advisor REC-4 / C-4):
        - Minimum 52-week initial training window (1 full seasonal cycle)
        - 13-week step size (quarterly)
        - 13-week test window per fold

    PROHIBITION: Never use random k-fold, stratified k-fold, or any
    non-temporal scheme. The lag-1 autocorrelation of y=0.76 would cause
    15-30% optimistic bias if adjacent weeks appeared in different folds.

    Args:
        df_train:          Training DataFrame with DatetimeIndex.
        min_train_weeks:   Minimum weeks in initial training fold (default 52).
        step_weeks:        Step size between folds in weeks (default 13).
        test_window_weeks: Validation window per fold in weeks (default 13).

    Returns:
        List of (train_index, val_index) pairs (DatetimeIndex tuples).
        Each train_index is the expanding window; val_index is the next
        test_window_weeks weeks immediately after the training window.
    """
    idx = df_train.index  # DatetimeIndex sorted ascending
    n = len(idx)
    splits = []

    start = min_train_weeks
    while start + test_window_weeks <= n:
        train_idx = idx[:start]
        val_idx = idx[start: start + test_window_weeks]
        splits.append((train_idx, val_idx))
        start += step_weeks

    return splits


# ---------------------------------------------------------------------------
# Feature engineering + scaling
# ---------------------------------------------------------------------------

def build_feature_matrix(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_set: list[str] | None = None,
) -> dict:
    """
    Apply feature engineering and scaling to train/test DataFrames.

    Leakage safety contract (per ml-theory-advisor LR-1, LR-2):
        1. create_features() is called with fit=True on df_train only.
           PCA scaler/model are fit on training data and stored in encoders.
        2. create_features() is called with fit=False (encoders from step 1)
           on df_test — transform-only, no re-fitting.
        3. StandardScaler is fit on X_train only, then applied to X_test.
           This prevents test-set distribution information leaking into
           training normalization.

    Args:
        df_train:    Training DataFrame (datetime-indexed, includes target y).
        df_test:     Test DataFrame (datetime-indexed, includes target y).
        feature_set: List of feature column names to use.
                     Defaults to RECOMMENDED_FEATURE_SET (67 features).

    Returns:
        Dict with keys:
            X_train_scaled: np.ndarray  — scaled training features
            X_test_scaled:  np.ndarray  — scaled test features (using train scaler)
            y_train:        pd.Series   — training target
            y_test:         pd.Series   — test target
            X_train:        pd.DataFrame — unscaled training features
            X_test:         pd.DataFrame — unscaled test features
            feature_names:  list[str]   — feature column names
            encoders:       dict        — fitted PCA scaler/model from create_features
            scaler:         StandardScaler — fitted on X_train
            train_index:    pd.DatetimeIndex
            test_index:     pd.DatetimeIndex
    """
    if feature_set is None:
        feature_set = PRIMARY_FEATURE_SET

    # --- Prepare raw DataFrames (reset index so create_features can sort by date) ---
    train_reset = df_train.reset_index()   # date becomes column again
    test_reset = df_test.reset_index()

    # Ensure 'date' column exists (was the index)
    if DATE_COL not in train_reset.columns:
        raise ValueError(
            f"Expected '{DATE_COL}' column after resetting index. "
            f"Columns found: {list(train_reset.columns)}"
        )

    # --- Feature engineering (fit on training only) ---
    X_train_all, encoders = create_features(train_reset, fit=True)
    X_test_all, _ = create_features(test_reset, fit=False, encoders=encoders)

    # --- Select feature set (filter to requested columns that exist) ---
    available_features = [f for f in feature_set if f in X_train_all.columns]
    missing = [f for f in feature_set if f not in X_train_all.columns]
    if missing:
        import warnings
        warnings.warn(
            f"Following features from feature_set not found in pipeline output "
            f"and will be excluded: {missing}",
            UserWarning,
            stacklevel=2,
        )

    X_train = X_train_all[available_features].copy()
    X_test = X_test_all[available_features].copy()

    # --- Extract target vectors ---
    y_train = df_train[TARGET_COL]
    y_test = df_test[TARGET_COL]

    # --- StandardScaler: fit on train, transform both (LR-1) ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values)
    X_test_scaled = scaler.transform(X_test.values)

    return {
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "X_train": X_train,
        "X_test": X_test,
        "feature_names": available_features,
        "encoders": encoders,
        "scaler": scaler,
        "train_index": df_train.index,
        "test_index": df_test.index,
    }


# ---------------------------------------------------------------------------
# Save processed artifacts
# ---------------------------------------------------------------------------

def save_processed_data(artifacts: dict, output_dir: str | Path | None = None) -> dict:
    """
    Persist all processed artifacts to data/processed/.

    Saved files:
        X_train.csv, X_test.csv     — unscaled feature DataFrames
        X_train_scaled.npy          — scaled training features (numpy)
        X_test_scaled.npy           — scaled test features (numpy)
        y_train.csv, y_test.csv     — target Series
        scaler.joblib               — fitted StandardScaler
        encoders.joblib             — fitted PCA scaler/model dict
        feature_names.json          — list of feature column names
        split_metadata.json         — split dates, shapes, feature counts

    Args:
        artifacts: Dict returned by build_feature_matrix().
        output_dir: Directory to save outputs. Defaults to PROCESSED_DIR.

    Returns:
        Dict mapping artifact name -> saved file path (str).
    """
    import json

    if output_dir is None:
        output_dir = PROCESSED_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = {}

    # DataFrames
    artifacts["X_train"].to_csv(output_dir / "X_train.csv")
    saved["X_train"] = str(output_dir / "X_train.csv")

    artifacts["X_test"].to_csv(output_dir / "X_test.csv")
    saved["X_test"] = str(output_dir / "X_test.csv")

    pd.DataFrame(
        artifacts["y_train"], columns=[TARGET_COL] if hasattr(artifacts["y_train"], "name") else None
    ).to_csv(output_dir / "y_train.csv")
    saved["y_train"] = str(output_dir / "y_train.csv")

    pd.DataFrame(
        artifacts["y_test"], columns=[TARGET_COL] if hasattr(artifacts["y_test"], "name") else None
    ).to_csv(output_dir / "y_test.csv")
    saved["y_test"] = str(output_dir / "y_test.csv")

    # Numpy arrays
    np.save(output_dir / "X_train_scaled.npy", artifacts["X_train_scaled"])
    saved["X_train_scaled"] = str(output_dir / "X_train_scaled.npy")

    np.save(output_dir / "X_test_scaled.npy", artifacts["X_test_scaled"])
    saved["X_test_scaled"] = str(output_dir / "X_test_scaled.npy")

    # Fitted objects
    joblib.dump(artifacts["scaler"], output_dir / "scaler.joblib")
    saved["scaler"] = str(output_dir / "scaler.joblib")

    joblib.dump(artifacts["encoders"], output_dir / "encoders.joblib")
    saved["encoders"] = str(output_dir / "encoders.joblib")

    # Metadata
    with open(output_dir / "feature_names.json", "w") as f:
        json.dump(artifacts["feature_names"], f, indent=2)
    saved["feature_names"] = str(output_dir / "feature_names.json")

    split_meta = {
        "train_start": str(artifacts["train_index"].min().date()),
        "train_end": str(artifacts["train_index"].max().date()),
        "test_start": str(artifacts["test_index"].min().date()),
        "test_end": str(artifacts["test_index"].max().date()),
        "n_train": int(len(artifacts["train_index"])),
        "n_test": int(len(artifacts["test_index"])),
        "n_features": len(artifacts["feature_names"]),
        "feature_names": artifacts["feature_names"],
        "train_ratio": round(
            len(artifacts["train_index"]) / (len(artifacts["train_index"]) + len(artifacts["test_index"])), 3
        ),
        "split_boundary": str(TRAIN_END_DATE.date()),
        "cv_min_train_weeks": CV_MIN_TRAIN_WEEKS,
        "cv_step_weeks": CV_STEP_WEEKS,
        "cv_test_window_weeks": CV_TEST_WINDOW_WEEKS,
        "timestamp": datetime.now().isoformat(),
    }
    with open(output_dir / "split_metadata.json", "w") as f:
        json.dump(split_meta, f, indent=2)
    saved["split_metadata"] = str(output_dir / "split_metadata.json")

    return saved


# ---------------------------------------------------------------------------
# Full pipeline entry point
# ---------------------------------------------------------------------------

def run_pipeline(
    raw_data_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    feature_set: list[str] | None = None,
    train_end: pd.Timestamp | None = None,
    test_start: pd.Timestamp | None = None,
    save: bool = True,
    verbose: bool = True,
) -> dict:
    """
    Execute the complete MMM data processing pipeline end-to-end.

    Steps:
        1. Load raw CSV data
        2. Clip negative Facebook/Youtube values to zero
        3. Temporal 75/25 chronological train/test split
        4. Feature engineering (fit on train only)
        5. StandardScaler (fit on train, transform both)
        6. Save all artifacts to data/processed/

    Args:
        raw_data_path: Path to data_mmm(in).csv. Defaults to RAW_DATA_PATH.
        output_dir:    Output directory. Defaults to data/processed/.
        feature_set:   Feature column list. Defaults to RECOMMENDED_FEATURE_SET.
        train_end:     Training cut-off date. Defaults to 2023-09-30.
        test_start:    Test start date. Defaults to 2023-10-01.
        save:          If True, save artifacts to disk.
        verbose:       If True, print progress to stdout.

    Returns:
        Dict containing all artifacts from build_feature_matrix() plus
        'saved_paths' key with saved file paths.
    """
    def log(msg: str):
        if verbose:
            print(f"[processing] {msg}")

    # Step 1: Load
    log(f"Loading raw data from {raw_data_path or RAW_DATA_PATH} ...")
    df = load_raw_data(raw_data_path)
    log(f"  Loaded {len(df)} rows, {len(df.columns)} columns | "
        f"date range: {df.index.min().date()} to {df.index.max().date()}")

    # Step 2: Clip negatives
    log("Clipping negative Facebook/Youtube values to zero ...")
    df = clip_negative_media(df)
    log(f"  Facebook min after clip: {df['Facebook'].min():.4f}")
    log(f"  Youtube  min after clip: {df['Youtube'].min():.4f}")

    # Step 3: Temporal split
    log("Applying temporal 75/25 chronological train/test split ...")
    df_train, df_test = temporal_split(df, train_end=train_end, test_start=test_start)
    log(f"  Train: {len(df_train)} rows | "
        f"{df_train.index.min().date()} to {df_train.index.max().date()}")
    log(f"  Test:  {len(df_test)} rows | "
        f"{df_test.index.min().date()} to {df_test.index.max().date()}")
    log(f"  Train ratio: {len(df_train) / (len(df_train) + len(df_test)):.1%}")

    # Step 4 + 5: Feature engineering + Scaling
    log("Running feature engineering pipeline (fit on train only) ...")
    artifacts = build_feature_matrix(df_train, df_test, feature_set=feature_set)
    n_feat = len(artifacts["feature_names"])
    log(f"  Feature matrix: {artifacts['X_train_scaled'].shape} train, "
        f"{artifacts['X_test_scaled'].shape} test")
    log(f"  Features selected: {n_feat}")

    # Generate and display CV splits for reference
    log("Generating walk-forward CV folds (for adstock lambda tuning) ...")
    cv_splits = make_walk_forward_cv_splits(df_train)
    log(f"  Walk-forward CV folds available: {len(cv_splits)}")
    log(f"  Fold 1: train={len(cv_splits[0][0])} weeks, val={len(cv_splits[0][1])} weeks")
    log(f"  Final fold: train={len(cv_splits[-1][0])} weeks, val={len(cv_splits[-1][1])} weeks")

    # Step 6: Save
    saved_paths = {}
    if save:
        log(f"Saving processed artifacts to {output_dir or PROCESSED_DIR} ...")
        saved_paths = save_processed_data(artifacts, output_dir=output_dir)
        log(f"  Saved {len(saved_paths)} artifact files.")

    artifacts["saved_paths"] = saved_paths
    artifacts["cv_splits"] = cv_splits
    artifacts["df_train_raw"] = df_train
    artifacts["df_test_raw"] = df_test

    log("Pipeline complete.")
    return artifacts


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json

    # Run full pipeline with default settings
    result = run_pipeline(verbose=True)

    # Summary
    print("\n=== Pipeline Summary ===")
    print(f"Train shape:  {result['X_train_scaled'].shape}")
    print(f"Test shape:   {result['X_test_scaled'].shape}")
    print(f"Features:     {len(result['feature_names'])}")
    print(f"CV folds:     {len(result['cv_splits'])}")
    print(f"Train period: {result['train_index'].min().date()} to {result['train_index'].max().date()}")
    print(f"Test period:  {result['test_index'].min().date()} to {result['test_index'].max().date()}")

    # Save developer report
    try:
        from src.ml_utils import save_agent_report

        report = {
            "status": "completed",
            "findings": {
                "summary": (
                    "Data processing pipeline implemented. "
                    f"{result['X_train_scaled'].shape[0]} training rows, "
                    f"{result['X_test_scaled'].shape[0]} test rows, "
                    f"{len(result['feature_names'])} features, "
                    f"{len(result['cv_splits'])} walk-forward CV folds."
                ),
                "details": {
                    "train_shape": list(result["X_train_scaled"].shape),
                    "test_shape": list(result["X_test_scaled"].shape),
                    "n_features": len(result["feature_names"]),
                    "n_cv_folds": len(result["cv_splits"]),
                    "train_period": {
                        "start": str(result["train_index"].min().date()),
                        "end": str(result["train_index"].max().date()),
                    },
                    "test_period": {
                        "start": str(result["test_index"].min().date()),
                        "end": str(result["test_index"].max().date()),
                    },
                },
            },
            "artifacts": list(result["saved_paths"].values()),
        }
        save_agent_report("developer_preprocessing", report)
        print("\nReport saved to .claude/reports/developer_preprocessing_report.json")
    except Exception as exc:
        print(f"[warn] Could not save report: {exc}")
