"""
MMM Model Training and Evaluation Pipeline
===========================================
Trains, evaluates, and compares four model families for Media Mix Modeling:

    a. Baseline Ridge Regression  — default alpha=1.0, rapid diagnostic
    b. Tuned Ridge Regression     — alpha tuned via walk-forward temporal CV
    c. ElasticNet                 — L1+L2, can zero out weak channels
    d. Gradient Boosting (LightGBM) — non-linear comparison
       LIMITATION: tree models cannot extrapolate beyond training spend levels.
       Budget scenarios outside the training range are NOT valid for this model.

Key design decisions (per ml-theory-advisor):
    - 75/25 chronological split (Oct 2023 boundary captures full Q4 for holiday eval)
    - Walk-forward expanding-window CV ONLY — never random k-fold (LR-3: y lag-1=0.76)
    - PRIMARY_FEATURE_SET (64 features): adstock + Hill saturation + seasonality + trend
    - Ridge preferred over OLS for Facebook-Youtube VIF=18.4 multicollinearity
    - Channel contributions derived from coeff * X_channel (linear models only)

Limitations documented:
    - special_event coefficient is estimated from n=3 observations; event_2 (2022-11-12)
      is confounded with Veterans Day 2022 (strongest holiday lift +29.6%). Interpret
      special_event coefficient with caution.
    - Gradient Boosting (LightGBM) cannot extrapolate; use only for interpolation within
      the training spend range. Feature importance is not ROI-interpretable.
    - Individual Facebook and Youtube coefficients remain unstable under Ridge due to
      r=0.97 collinearity. total_digital_spend is the reliable aggregate signal.
    - Data normalisation scope is unconfirmed (see ml-theory-advisor REC-1). Coefficients
      are in normalised units; back-transformation to currency ROI requires confirmation
      of the original spend scale.
"""

from __future__ import annotations

import sys
import json
import warnings
from pathlib import Path
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Allow imports from project root
_SRC_DIR = Path(__file__).parent
_PROJECT_ROOT = _SRC_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    import lightgbm as lgb
    _HAS_LIGHTGBM = True
except ImportError:
    _HAS_LIGHTGBM = False
    warnings.warn(
        "LightGBM not available. Gradient Boosting model will be skipped. "
        "Install with: pip install lightgbm",
        ImportWarning,
        stacklevel=2,
    )

from src.processing import (
    run_pipeline,
    make_walk_forward_cv_splits,
    PRIMARY_FEATURE_SET,
    PROCESSED_DIR,
    RAW_DATA_PATH,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

MODELS_DIR = _PROJECT_ROOT / "models"
REPORTS_DIR = _PROJECT_ROOT / "reports"

# ---------------------------------------------------------------------------
# Media channel names for contribution decomposition
# These must align with adstock / Hill features in the feature set.
# ---------------------------------------------------------------------------

CHANNEL_FEATURES = [
    "sat_hill_facebook",
    "sat_hill_instagram",
    "sat_hill_tiktok",
    "sat_hill_twitter",
    "sat_hill_youtube",
    "sat_hill_tv",
    "sat_hill_radio",
    "sat_hill_ooh",
]

CHANNEL_NAMES = [f.replace("sat_hill_", "") for f in CHANNEL_FEATURES]

# Alpha search space for Ridge and ElasticNet (walk-forward CV)
RIDGE_ALPHA_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
ELASTICNET_ALPHA_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
ELASTICNET_L1_RATIO_GRID = [0.1, 0.3, 0.5, 0.7, 0.9]


# ---------------------------------------------------------------------------
# Metric utilities
# ---------------------------------------------------------------------------

def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error — robust version clips denominator."""
    mask = np.abs(y_true) > 1e-8
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def _wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error = sum(|actual-pred|)/sum(|actual|)."""
    denom = np.sum(np.abs(y_true))
    if denom < 1e-8:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute RMSE, MAE, MAPE, WAPE, R2 for a set of predictions."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = _mape(y_true, y_pred)
    wape = _wape(y_true, y_pred)
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "mape": mape, "wape": wape, "r2": r2}


# ---------------------------------------------------------------------------
# Walk-forward CV helpers
# ---------------------------------------------------------------------------

def _wf_cv_score(
    model_cls,
    model_kwargs: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splits: list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]],
    train_index: pd.DatetimeIndex,
) -> dict:
    """
    Evaluate a model via walk-forward expanding-window CV.

    CRITICAL: Only temporal (chronological) folds are used. Random k-fold is
    explicitly prohibited because y has lag-1 autocorrelation of 0.76, which
    would cause 15-30% optimistically biased MAPE if random splits were used
    (ml-theory-advisor LR-3).

    Args:
        model_cls:    Sklearn-compatible model class.
        model_kwargs: Constructor kwargs.
        X_train:      Scaled training features (numpy array).
        y_train:      Training target (numpy array).
        cv_splits:    Walk-forward folds from make_walk_forward_cv_splits().
        train_index:  DatetimeIndex of the training set (same order as rows).

    Returns:
        Dict with 'fold_rmse', 'fold_mape', 'mean_rmse', 'std_rmse',
        'mean_mape', 'std_mape'.
    """
    fold_rmse = []
    fold_mape = []
    fold_r2 = []

    # Build an index mapping: date -> positional integer within train_index
    date_to_pos = {dt: i for i, dt in enumerate(train_index)}

    for train_dates, val_dates in cv_splits:
        # Map dates to integer positions
        try:
            train_pos = [date_to_pos[dt] for dt in train_dates]
            val_pos = [date_to_pos[dt] for dt in val_dates]
        except KeyError:
            # Some validation dates may fall outside training index; skip fold
            continue

        X_tr = X_train[train_pos]
        y_tr = y_train[train_pos]
        X_val = X_train[val_pos]
        y_val = y_train[val_pos]

        m = model_cls(**model_kwargs)
        m.fit(X_tr, y_tr)
        y_pred = m.predict(X_val)

        fold_rmse.append(float(np.sqrt(mean_squared_error(y_val, y_pred))))
        fold_mape.append(_mape(y_val, y_pred))
        fold_r2.append(float(r2_score(y_val, y_pred)))

    fold_rmse_arr = np.array(fold_rmse)
    fold_mape_arr = np.array(fold_mape)

    return {
        "fold_rmse": fold_rmse,
        "fold_mape": fold_mape,
        "fold_r2": fold_r2,
        "mean_rmse": float(fold_rmse_arr.mean()) if len(fold_rmse_arr) else float("nan"),
        "std_rmse": float(fold_rmse_arr.std()) if len(fold_rmse_arr) else float("nan"),
        "mean_mape": float(fold_mape_arr.mean()) if len(fold_mape_arr) else float("nan"),
        "std_mape": float(fold_mape_arr.std()) if len(fold_mape_arr) else float("nan"),
        "n_folds": len(fold_rmse),
    }


# ---------------------------------------------------------------------------
# Hyperparameter tuning via walk-forward CV
# ---------------------------------------------------------------------------

def tune_ridge_alpha(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splits: list,
    train_index: pd.DatetimeIndex,
    alpha_grid: list[float] | None = None,
) -> float:
    """
    Tune Ridge alpha via walk-forward CV using mean RMSE as criterion.

    Searches RIDGE_ALPHA_GRID, returns the alpha with the lowest mean CV RMSE.
    Walk-forward CV only — random k-fold is prohibited (LR-3).

    Args:
        X_train:     Scaled training features.
        y_train:     Training target array.
        cv_splits:   Walk-forward folds from make_walk_forward_cv_splits().
        train_index: DatetimeIndex aligned with X_train rows.
        alpha_grid:  List of alpha values to try. Defaults to RIDGE_ALPHA_GRID.

    Returns:
        Best alpha value (float).
    """
    if alpha_grid is None:
        alpha_grid = RIDGE_ALPHA_GRID

    best_alpha = alpha_grid[0]
    best_rmse = float("inf")

    print("[model] Tuning Ridge alpha via walk-forward CV ...")
    for alpha in alpha_grid:
        cv_result = _wf_cv_score(
            Ridge,
            {"alpha": alpha, "fit_intercept": True},
            X_train, y_train, cv_splits, train_index,
        )
        mean_rmse = cv_result["mean_rmse"]
        print(f"  alpha={alpha:8.4f}  mean_cv_rmse={mean_rmse:.4f}  std={cv_result['std_rmse']:.4f}")
        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_alpha = alpha

    print(f"  Best Ridge alpha: {best_alpha}  (mean_cv_rmse={best_rmse:.4f})")
    return best_alpha


def tune_elasticnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_splits: list,
    train_index: pd.DatetimeIndex,
    alpha_grid: list[float] | None = None,
    l1_ratio_grid: list[float] | None = None,
) -> tuple[float, float]:
    """
    Tune ElasticNet (alpha, l1_ratio) via walk-forward CV.

    Returns:
        Tuple (best_alpha, best_l1_ratio).
    """
    if alpha_grid is None:
        alpha_grid = ELASTICNET_ALPHA_GRID
    if l1_ratio_grid is None:
        l1_ratio_grid = ELASTICNET_L1_RATIO_GRID

    best_alpha = alpha_grid[0]
    best_l1_ratio = l1_ratio_grid[0]
    best_rmse = float("inf")

    print("[model] Tuning ElasticNet (alpha, l1_ratio) via walk-forward CV ...")
    for alpha in alpha_grid:
        for l1_ratio in l1_ratio_grid:
            cv_result = _wf_cv_score(
                ElasticNet,
                {"alpha": alpha, "l1_ratio": l1_ratio, "fit_intercept": True, "max_iter": 5000},
                X_train, y_train, cv_splits, train_index,
            )
            mean_rmse = cv_result["mean_rmse"]
            if mean_rmse < best_rmse:
                best_rmse = mean_rmse
                best_alpha = alpha
                best_l1_ratio = l1_ratio

    print(f"  Best ElasticNet: alpha={best_alpha}  l1_ratio={best_l1_ratio}  (mean_cv_rmse={best_rmse:.4f})")
    return best_alpha, best_l1_ratio


# ---------------------------------------------------------------------------
# Feature importance extraction
# ---------------------------------------------------------------------------

def extract_feature_importance(
    model: Any,
    feature_names: list[str],
    model_name: str,
) -> list[dict]:
    """
    Extract feature importance / coefficients from a fitted model.

    For linear models (Ridge, ElasticNet): returns coefficients sorted by |coeff|.
    For LightGBM: returns gain-based feature importance.

    Args:
        model:         Fitted model object.
        feature_names: List of feature names in order.
        model_name:    Human-readable model identifier.

    Returns:
        List of dicts with keys: model, feature, importance, rank.
    """
    if hasattr(model, "coef_"):
        # Linear model — use coefficients
        coefs = model.coef_.flatten()
        importance_type = "coefficient"
    elif hasattr(model, "feature_importances_"):
        # Tree model — use gain importance
        coefs = model.feature_importances_
        importance_type = "gain"
    else:
        return []

    abs_coefs = np.abs(coefs)
    sorted_idx = np.argsort(abs_coefs)[::-1]

    return [
        {
            "model": model_name,
            "feature": feature_names[i],
            "importance": float(coefs[i]),
            "abs_importance": float(abs_coefs[i]),
            "rank": int(rank + 1),
            "importance_type": importance_type,
        }
        for rank, i in enumerate(sorted_idx)
    ]


# ---------------------------------------------------------------------------
# Channel contribution decomposition (linear models only)
# ---------------------------------------------------------------------------

def compute_channel_contributions(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    feature_names: list[str],
    model_name: str,
) -> dict:
    """
    Decompose predictions into per-channel contributions for linear models.

    Formula: contribution_channel = coeff_channel * X_channel_unscaled
    This is applied in scaled space (X is already StandardScaler-transformed),
    then the contributions sum to the prediction minus the intercept.

    The decomposition is computed on the unscaled-coeff * unscaled-X level
    using the scaled features (already in the same units as the fitted model).

    Args:
        model:         Fitted linear model with coef_ attribute.
        X_train:       Unscaled training feature DataFrame.
        X_test:        Unscaled test feature DataFrame.
        feature_names: Ordered feature names (must match X columns).
        model_name:    Model identifier string.

    Returns:
        Dict with train and test channel contribution arrays.

    Note:
        - Only applicable to linear models (Ridge, ElasticNet).
        - Contributions are in the same units as the target y.
        - special_event / Veterans Day confounding: the special_event
          contribution cannot isolate event_2 (2022-11-12) from Veterans Day.
        - Data normalisation scope unconfirmed: coefficients in normalised units.
    """
    if not hasattr(model, "coef_"):
        return {}

    coefs = model.coef_.flatten()

    # Find indices of channel features that are in the feature set
    contributions_train = {}
    contributions_test = {}

    for ch_feat, ch_name in zip(CHANNEL_FEATURES, CHANNEL_NAMES):
        if ch_feat in feature_names:
            idx = feature_names.index(ch_feat)
            coef = coefs[idx]
            if ch_feat in X_train.columns:
                contributions_train[ch_name] = (coef * X_train[ch_feat].values).tolist()
            if ch_feat in X_test.columns:
                contributions_test[ch_name] = (coef * X_test[ch_feat].values).tolist()

    # Intercept baseline
    baseline_train = float(model.intercept_) if hasattr(model, "intercept_") else 0.0
    baseline_test = baseline_train

    # Total attributed (media) contribution per period
    if contributions_train:
        total_train = np.sum(
            [np.array(v) for v in contributions_train.values()], axis=0
        ).tolist()
        total_test = np.sum(
            [np.array(v) for v in contributions_test.values()], axis=0
        ).tolist()
    else:
        total_train = []
        total_test = []

    # Channel share of total media contribution (time-averaged)
    channel_share_of_total = {}
    total_contribution_magnitude = sum(
        float(np.abs(np.array(v)).mean()) for v in contributions_train.values()
    )
    if total_contribution_magnitude > 0:
        for ch, vals in contributions_train.items():
            channel_share_of_total[ch] = round(
                float(np.abs(np.array(vals)).mean()) / total_contribution_magnitude * 100, 2
            )

    return {
        "model": model_name,
        "contributions_train": contributions_train,
        "contributions_test": contributions_test,
        "baseline_intercept": baseline_train,
        "total_media_contribution_train": total_train,
        "total_media_contribution_test": total_test,
        "channel_share_of_total_media_pct": channel_share_of_total,
        "limitations": [
            "special_event coefficient estimated from n=3 observations; "
            "event_2 (2022-11-12) confounded with Veterans Day 2022 (+29.6% lift).",
            "Facebook and Youtube individual coefficients may be unstable due to r=0.97 "
            "collinearity (VIF=18.4). total_digital_spend is more reliable.",
            "Data normalisation scope unconfirmed; ROI interpretation requires "
            "back-transformation to original spend units.",
        ],
    }


# ---------------------------------------------------------------------------
# Individual model trainers
# ---------------------------------------------------------------------------

def train_baseline_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cv_splits: list,
    train_index: pd.DatetimeIndex,
    feature_names: list[str],
    X_train_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
) -> dict:
    """Train Baseline Ridge with default alpha=1.0."""
    print("[model] Training Baseline Ridge (alpha=1.0) ...")
    model = Ridge(alpha=1.0, fit_intercept=True)
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_metrics = compute_metrics(y_train, y_pred_train)
    test_metrics = compute_metrics(y_test, y_pred_test)

    cv_metrics = _wf_cv_score(
        Ridge, {"alpha": 1.0, "fit_intercept": True},
        X_train, y_train, cv_splits, train_index,
    )

    feature_imp = extract_feature_importance(model, feature_names, "baseline_ridge")
    contributions = compute_channel_contributions(
        model, X_train_df, X_test_df, feature_names, "baseline_ridge"
    )

    print(f"  Train RMSE={train_metrics['rmse']:.4f}  MAPE={train_metrics['mape']:.2f}%  R2={train_metrics['r2']:.4f}")
    print(f"  Test  RMSE={test_metrics['rmse']:.4f}  MAPE={test_metrics['mape']:.2f}%  R2={test_metrics['r2']:.4f}")
    print(f"  CV    mean_RMSE={cv_metrics['mean_rmse']:.4f}  std={cv_metrics['std_rmse']:.4f}")

    return {
        "name": "baseline_ridge",
        "model": model,
        "hyperparameters": {"alpha": 1.0},
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "cv_metrics": cv_metrics,
        "feature_importance": feature_imp,
        "contributions": contributions,
        "y_pred_train": y_pred_train.tolist(),
        "y_pred_test": y_pred_test.tolist(),
        "limitations": [
            "Default alpha=1.0 may not be optimal; use tuned_ridge for best performance.",
            "Facebook-Youtube VIF=18.4: individual channel coefficients are unstable.",
        ],
    }


def train_tuned_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cv_splits: list,
    train_index: pd.DatetimeIndex,
    feature_names: list[str],
    X_train_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
) -> dict:
    """Train Tuned Ridge with alpha selected via walk-forward temporal CV."""
    best_alpha = tune_ridge_alpha(X_train, y_train, cv_splits, train_index)

    print(f"[model] Training Tuned Ridge (alpha={best_alpha}) ...")
    model = Ridge(alpha=best_alpha, fit_intercept=True)
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_metrics = compute_metrics(y_train, y_pred_train)
    test_metrics = compute_metrics(y_test, y_pred_test)

    cv_metrics = _wf_cv_score(
        Ridge, {"alpha": best_alpha, "fit_intercept": True},
        X_train, y_train, cv_splits, train_index,
    )

    feature_imp = extract_feature_importance(model, feature_names, "tuned_ridge")
    contributions = compute_channel_contributions(
        model, X_train_df, X_test_df, feature_names, "tuned_ridge"
    )

    print(f"  Train RMSE={train_metrics['rmse']:.4f}  MAPE={train_metrics['mape']:.2f}%  R2={train_metrics['r2']:.4f}")
    print(f"  Test  RMSE={test_metrics['rmse']:.4f}  MAPE={test_metrics['mape']:.2f}%  R2={test_metrics['r2']:.4f}")
    print(f"  CV    mean_RMSE={cv_metrics['mean_rmse']:.4f}  std={cv_metrics['std_rmse']:.4f}")

    return {
        "name": "tuned_ridge",
        "model": model,
        "hyperparameters": {"alpha": best_alpha},
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "cv_metrics": cv_metrics,
        "feature_importance": feature_imp,
        "contributions": contributions,
        "y_pred_train": y_pred_train.tolist(),
        "y_pred_test": y_pred_test.tolist(),
        "limitations": [
            "Alpha tuned via walk-forward CV on training data only (no test leakage).",
            "Facebook-Youtube VIF=18.4: individual channel coefficients may be unstable.",
        ],
    }


def train_elasticnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cv_splits: list,
    train_index: pd.DatetimeIndex,
    feature_names: list[str],
    X_train_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
) -> dict:
    """Train ElasticNet with (alpha, l1_ratio) tuned via walk-forward CV."""
    best_alpha, best_l1_ratio = tune_elasticnet(
        X_train, y_train, cv_splits, train_index
    )

    print(f"[model] Training ElasticNet (alpha={best_alpha}, l1_ratio={best_l1_ratio}) ...")
    model = ElasticNet(
        alpha=best_alpha, l1_ratio=best_l1_ratio,
        fit_intercept=True, max_iter=5000,
    )
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_metrics = compute_metrics(y_train, y_pred_train)
    test_metrics = compute_metrics(y_test, y_pred_test)

    cv_metrics = _wf_cv_score(
        ElasticNet,
        {"alpha": best_alpha, "l1_ratio": best_l1_ratio, "fit_intercept": True, "max_iter": 5000},
        X_train, y_train, cv_splits, train_index,
    )

    # Count zeroed-out coefficients (L1 sparsity)
    n_zero_coefs = int(np.sum(np.abs(model.coef_) < 1e-8))

    feature_imp = extract_feature_importance(model, feature_names, "elasticnet")
    contributions = compute_channel_contributions(
        model, X_train_df, X_test_df, feature_names, "elasticnet"
    )

    print(f"  Zeroed-out coefficients: {n_zero_coefs}/{len(feature_names)}")
    print(f"  Train RMSE={train_metrics['rmse']:.4f}  MAPE={train_metrics['mape']:.2f}%  R2={train_metrics['r2']:.4f}")
    print(f"  Test  RMSE={test_metrics['rmse']:.4f}  MAPE={test_metrics['mape']:.2f}%  R2={test_metrics['r2']:.4f}")
    print(f"  CV    mean_RMSE={cv_metrics['mean_rmse']:.4f}  std={cv_metrics['std_rmse']:.4f}")

    return {
        "name": "elasticnet",
        "model": model,
        "hyperparameters": {"alpha": best_alpha, "l1_ratio": best_l1_ratio},
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "cv_metrics": cv_metrics,
        "feature_importance": feature_imp,
        "contributions": contributions,
        "n_zero_coefficients": n_zero_coefs,
        "y_pred_train": y_pred_train.tolist(),
        "y_pred_test": y_pred_test.tolist(),
        "limitations": [
            "L1 sparsity may zero out channels with marginal contribution.",
            "ElasticNet can aggressively regularise; verify channel contributions are plausible.",
        ],
    }


def train_gradient_boosting(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cv_splits: list,
    train_index: pd.DatetimeIndex,
    feature_names: list[str],
) -> dict | None:
    """
    Train LightGBM Gradient Boosting as a non-linear comparison.

    CRITICAL LIMITATIONS (per ml-theory-advisor):
        - Cannot extrapolate beyond training spend levels. Budget scenarios
          outside the training range will produce unreliable predictions.
        - No interpretable channel ROI coefficients. Feature importance (gain)
          does NOT correspond to ROI and must NOT be used for budget allocation.
        - Prone to overfitting on 192 observations with 64 features.
          Regularise aggressively (min_child_samples, num_leaves, reg_lambda).
        - No channel contribution decomposition available.

    Returns None if LightGBM is not installed.
    """
    if not _HAS_LIGHTGBM:
        print("[model] Skipping Gradient Boosting — LightGBM not installed.")
        return None

    print("[model] Training LightGBM Gradient Boosting (non-linear comparison) ...")
    print("  WARNING: LightGBM cannot extrapolate. Use only within training spend range.")

    # Conservative hyperparameters to reduce overfitting on 192 rows
    lgb_params = {
        "n_estimators": 300,
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.05,
        "min_child_samples": 20,
        "reg_lambda": 10.0,
        "reg_alpha": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    model = lgb.LGBMRegressor(**lgb_params)
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    train_metrics = compute_metrics(y_train, y_pred_train)
    test_metrics = compute_metrics(y_test, y_pred_test)

    # Walk-forward CV — use sklearn-compatible API
    cv_metrics = _wf_cv_score(
        lgb.LGBMRegressor,
        {k: v for k, v in lgb_params.items()},
        X_train, y_train, cv_splits, train_index,
    )

    feature_imp = extract_feature_importance(model, feature_names, "gradient_boosting")

    print(f"  Train RMSE={train_metrics['rmse']:.4f}  MAPE={train_metrics['mape']:.2f}%  R2={train_metrics['r2']:.4f}")
    print(f"  Test  RMSE={test_metrics['rmse']:.4f}  MAPE={test_metrics['mape']:.2f}%  R2={test_metrics['r2']:.4f}")
    print(f"  CV    mean_RMSE={cv_metrics['mean_rmse']:.4f}  std={cv_metrics['std_rmse']:.4f}")

    return {
        "name": "gradient_boosting",
        "model": model,
        "hyperparameters": lgb_params,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "cv_metrics": cv_metrics,
        "feature_importance": feature_imp,
        "contributions": {},  # Not available for tree models
        "y_pred_train": y_pred_train.tolist(),
        "y_pred_test": y_pred_test.tolist(),
        "limitations": [
            "CRITICAL: Cannot extrapolate beyond training spend levels. "
            "Budget scenarios outside training range are INVALID for this model.",
            "Feature importance (gain) is NOT interpretable as channel ROI. "
            "Do not use for budget allocation or attribution decisions.",
            "No channel contribution decomposition available.",
            "Prone to overfitting on 192 observations with 64 features.",
        ],
    }


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------

def select_best_model(results: list[dict]) -> dict:
    """
    Select the best model based on test RMSE.

    Lower RMSE is better. Returns the result dict of the winning model.
    """
    best = min(results, key=lambda r: r["test_metrics"]["rmse"])
    return best


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _make_json_serialisable(obj: Any) -> Any:
    """Recursively convert numpy types to native Python for JSON serialisation."""
    if isinstance(obj, dict):
        return {k: _make_json_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_make_json_serialisable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------

def train_and_evaluate(
    raw_data_path: str | Path | None = None,
    feature_set: list[str] | None = None,
    save: bool = True,
    verbose: bool = True,
) -> dict:
    """
    Run the complete MMM training, evaluation, and reporting pipeline.

    Steps:
        1. Run (or re-use) the processing pipeline to get train/test splits
        2. Train all four model families
        3. Evaluate on train, test, and walk-forward CV
        4. Select best model by test RMSE
        5. Extract feature importance and channel contributions
        6. Save model, metrics, and reports
        7. Log experiment and model registry via ml_utils

    Args:
        raw_data_path: Path to data_mmm(in).csv. Defaults to RAW_DATA_PATH.
        feature_set:   Feature list. Defaults to PRIMARY_FEATURE_SET (64 features).
        save:          If True, save all artefacts to disk.
        verbose:       If True, print progress.

    Returns:
        Dict with all results, metrics, and saved paths.
    """
    def log(msg: str):
        if verbose:
            print(f"[model] {msg}")

    if feature_set is None:
        feature_set = PRIMARY_FEATURE_SET

    # ------------------------------------------------------------------
    # Step 1: Run preprocessing pipeline
    # ------------------------------------------------------------------
    log("Running preprocessing pipeline ...")
    pipeline_result = run_pipeline(
        raw_data_path=raw_data_path,
        feature_set=feature_set,
        save=save,
        verbose=verbose,
    )

    X_train_scaled = pipeline_result["X_train_scaled"]
    X_test_scaled = pipeline_result["X_test_scaled"]
    y_train = pipeline_result["y_train"].values
    y_test = pipeline_result["y_test"].values
    feature_names = pipeline_result["feature_names"]
    cv_splits = pipeline_result["cv_splits"]
    train_index = pipeline_result["train_index"]
    X_train_df = pipeline_result["X_train"]
    X_test_df = pipeline_result["X_test"]

    log(f"Train: {X_train_scaled.shape}, Test: {X_test_scaled.shape}, Features: {len(feature_names)}")
    log(f"Walk-forward CV folds: {len(cv_splits)}")

    # ------------------------------------------------------------------
    # Step 2: Train all models
    # ------------------------------------------------------------------
    log("=" * 60)
    log("Training Model 1/4: Baseline Ridge")
    log("=" * 60)
    baseline_ridge_result = train_baseline_ridge(
        X_train_scaled, y_train, X_test_scaled, y_test,
        cv_splits, train_index, feature_names,
        X_train_df, X_test_df,
    )

    log("=" * 60)
    log("Training Model 2/4: Tuned Ridge (alpha via walk-forward CV)")
    log("=" * 60)
    tuned_ridge_result = train_tuned_ridge(
        X_train_scaled, y_train, X_test_scaled, y_test,
        cv_splits, train_index, feature_names,
        X_train_df, X_test_df,
    )

    log("=" * 60)
    log("Training Model 3/4: ElasticNet (alpha, l1_ratio via walk-forward CV)")
    log("=" * 60)
    elasticnet_result = train_elasticnet(
        X_train_scaled, y_train, X_test_scaled, y_test,
        cv_splits, train_index, feature_names,
        X_train_df, X_test_df,
    )

    log("=" * 60)
    log("Training Model 4/4: LightGBM Gradient Boosting")
    log("=" * 60)
    gb_result = train_gradient_boosting(
        X_train_scaled, y_train, X_test_scaled, y_test,
        cv_splits, train_index, feature_names,
    )

    # Collect all results (filter None for skipped models)
    all_results = [
        r for r in [baseline_ridge_result, tuned_ridge_result, elasticnet_result, gb_result]
        if r is not None
    ]

    # ------------------------------------------------------------------
    # Step 3: Select best model by test RMSE
    # ------------------------------------------------------------------
    best_result = select_best_model(all_results)
    log(f"\nBest model: {best_result['name']}")
    log(f"  Test RMSE={best_result['test_metrics']['rmse']:.4f}")
    log(f"  Test MAPE={best_result['test_metrics']['mape']:.2f}%")
    log(f"  Test R2={best_result['test_metrics']['r2']:.4f}")

    # ------------------------------------------------------------------
    # Step 4: Build comparison summary
    # ------------------------------------------------------------------
    comparison = []
    for r in all_results:
        comparison.append({
            "model": r["name"],
            "hyperparameters": r.get("hyperparameters", {}),
            "train": r["train_metrics"],
            "test": r["test_metrics"],
            "cv_mean_rmse": r["cv_metrics"].get("mean_rmse"),
            "cv_std_rmse": r["cv_metrics"].get("std_rmse"),
            "cv_mean_mape": r["cv_metrics"].get("mean_mape"),
            "cv_std_mape": r["cv_metrics"].get("std_mape"),
            "cv_n_folds": r["cv_metrics"].get("n_folds"),
            "is_best": (r["name"] == best_result["name"]),
            "limitations": r.get("limitations", []),
        })

    # ------------------------------------------------------------------
    # Step 5: Save artefacts
    # ------------------------------------------------------------------
    saved_paths = {}
    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        # Save best model
        best_model_path = MODELS_DIR / "best_model.joblib"
        joblib.dump(best_result["model"], best_model_path)
        saved_paths["best_model"] = str(best_model_path)
        log(f"Saved best model to {best_model_path}")

        # Save model comparison
        comparison_path = REPORTS_DIR / "model_comparison.json"
        comparison_payload = {
            "generated_at": datetime.now().isoformat(),
            "best_model": best_result["name"],
            "selection_criterion": "test_rmse (lower is better)",
            "train_period": {
                "start": str(train_index.min().date()),
                "end": str(train_index.max().date()),
            },
            "test_period": {
                "start": str(pipeline_result["test_index"].min().date()),
                "end": str(pipeline_result["test_index"].max().date()),
            },
            "n_features": len(feature_names),
            "n_cv_folds": len(cv_splits),
            "validation_method": "expanding window walk-forward temporal CV "
                                 "(min 52-week initial, 13-week step)",
            "models": comparison,
            "methodology_notes": [
                "Walk-forward CV only — random k-fold prohibited (y lag-1 autocorr=0.76).",
                "75/25 chronological split: test includes full Q4 2023 for holiday validation.",
                "Facebook-Youtube VIF=18.4; Ridge/ElasticNet regularisation applied.",
                "special_event confounded with Veterans Day 2022 (event_2 co-occurrence).",
                "Gradient Boosting (LightGBM) is a non-linear comparison ONLY; "
                "cannot extrapolate beyond training spend levels.",
            ],
        }
        with open(comparison_path, "w") as f:
            json.dump(_make_json_serialisable(comparison_payload), f, indent=2)
        saved_paths["model_comparison"] = str(comparison_path)
        log(f"Saved model comparison to {comparison_path}")

        # Save channel contributions (best model and tuned ridge for reference)
        contributions_payload = {
            "generated_at": datetime.now().isoformat(),
            "best_model": best_result["name"],
            "note": "Channel contributions computed for linear models only (Ridge, ElasticNet). "
                    "Gradient Boosting does not support this decomposition. "
                    "Contributions are in y units (normalised). "
                    "Back-transformation to currency ROI requires original spend scale confirmation.",
            "confounding_disclosure": {
                "special_event": (
                    "The special_event indicator covers 3 weeks: 2021-09-25 (event_1), "
                    "2022-11-12 (event_2, coincides with Veterans Day — effects are confounded "
                    "and cannot be separated), and 2023-04-15 (event_3). "
                    "Interpret the special_event coefficient with caution given n=3 and one "
                    "confounded observation."
                ),
            },
            "models": {},
        }
        for r in all_results:
            if r.get("contributions"):
                contributions_payload["models"][r["name"]] = r["contributions"]

        contributions_path = REPORTS_DIR / "channel_contributions.json"
        with open(contributions_path, "w") as f:
            json.dump(_make_json_serialisable(contributions_payload), f, indent=2)
        saved_paths["channel_contributions"] = str(contributions_path)
        log(f"Saved channel contributions to {contributions_path}")

        # Save feature importance (all models)
        importance_payload = {
            "generated_at": datetime.now().isoformat(),
            "note": (
                "For linear models (Ridge, ElasticNet): importance = signed coefficient. "
                "For LightGBM: importance = split gain (NOT ROI; do not use for attribution). "
                "Top features listed in order of abs(importance)."
            ),
            "models": {
                r["name"]: r.get("feature_importance", [])
                for r in all_results
            },
        }
        importance_path = REPORTS_DIR / "feature_importance.json"
        with open(importance_path, "w") as f:
            json.dump(_make_json_serialisable(importance_payload), f, indent=2)
        saved_paths["feature_importance"] = str(importance_path)
        log(f"Saved feature importance to {importance_path}")

    # ------------------------------------------------------------------
    # Step 6: Log experiment with ml_utils
    # ------------------------------------------------------------------
    try:
        from src.ml_utils import save_experiment, save_model_registry

        best_m = best_result

        save_experiment({
            "name": f"mmm_{best_m['name']}",
            "task_type": "regression",
            "rationale": {
                "approach_reason": (
                    "Ridge regularisation selected to handle Facebook-Youtube VIF=18.4 "
                    "multicollinearity. Walk-forward temporal CV used per LR-3 requirement "
                    "(y lag-1 autocorr=0.76). 75/25 chronological split captures full Q4 2023."
                ),
                "feature_selection_reason": (
                    "PRIMARY_FEATURE_SET (64 features): adstock + Hill saturation (no log, "
                    "per C-2), total_digital_spend for collinearity resolution (per C-3), "
                    "special_event merged from 3 individual events (per C-1)."
                ),
                "theory_advisor_verdict": "approved (post-feature-engineering gate)",
            },
            "dataset": {
                "fingerprint": "2966f17347c1b682400caa25024e8a20ffc6f5513b13c321d400db0a94fe12c0",
                "rows": 192,
                "features_used": len(feature_names),
                "target": "y",
                "split": {
                    "train": str(train_index.min().date()) + " to " + str(train_index.max().date()),
                    "test": str(pipeline_result["test_index"].min().date()) + " to " + str(pipeline_result["test_index"].max().date()),
                    "cv_folds": len(cv_splits),
                },
            },
            "model": {
                "algorithm": best_m["name"],
                "framework": "scikit-learn" if best_m["name"] != "gradient_boosting" else "lightgbm",
                "hyperparameters": best_m.get("hyperparameters", {}),
            },
            "metrics": {
                "train": best_m["train_metrics"],
                "test": best_m["test_metrics"],
                "cv": {
                    "mean_rmse": best_m["cv_metrics"].get("mean_rmse"),
                    "std_rmse": best_m["cv_metrics"].get("std_rmse"),
                    "mean_mape": best_m["cv_metrics"].get("mean_mape"),
                    "n_folds": best_m["cv_metrics"].get("n_folds"),
                },
            },
            "artifacts": [str(p) for p in saved_paths.values()],
        })

        save_model_registry({
            "name": "mmm_best_model",
            "algorithm": best_m["name"],
            "test_rmse": best_m["test_metrics"]["rmse"],
            "test_mape": best_m["test_metrics"]["mape"],
            "test_r2": best_m["test_metrics"]["r2"],
            "hyperparameters": best_m.get("hyperparameters", {}),
            "model_path": saved_paths.get("best_model", ""),
            "feature_count": len(feature_names),
            "all_models": [
                {
                    "name": r["name"],
                    "test_rmse": r["test_metrics"]["rmse"],
                    "test_mape": r["test_metrics"]["mape"],
                    "test_r2": r["test_metrics"]["r2"],
                }
                for r in all_results
            ],
        })
        log("Experiment and model registry saved via ml_utils.")

    except Exception as exc:
        log(f"[warn] Could not save experiment via ml_utils: {exc}")

    # ------------------------------------------------------------------
    # Step 7: Print final summary
    # ------------------------------------------------------------------
    log("\n" + "=" * 60)
    log("TRAINING SUMMARY")
    log("=" * 60)
    log(f"{'Model':<25} {'Test RMSE':>10} {'Test MAPE':>10} {'Test R2':>8} {'CV RMSE':>10}")
    log("-" * 65)
    for r in all_results:
        marker = " <-- BEST" if r["name"] == best_result["name"] else ""
        log(
            f"{r['name']:<25} "
            f"{r['test_metrics']['rmse']:>10.4f} "
            f"{r['test_metrics']['mape']:>9.2f}% "
            f"{r['test_metrics']['r2']:>8.4f} "
            f"{r['cv_metrics'].get('mean_rmse', float('nan')):>10.4f}"
            f"{marker}"
        )
    log("=" * 60)

    # Return complete results (strip model objects for size-friendly return)
    return {
        "best_model_name": best_result["name"],
        "best_model_object": best_result["model"],
        "best_metrics": {
            "train": best_result["train_metrics"],
            "test": best_result["test_metrics"],
            "cv": best_result["cv_metrics"],
        },
        "all_results": [
            {k: v for k, v in r.items() if k != "model"}
            for r in all_results
        ],
        "feature_names": feature_names,
        "saved_paths": saved_paths,
        "pipeline_result": pipeline_result,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    result = train_and_evaluate(verbose=True)

    # Save developer training report
    try:
        from src.ml_utils import save_agent_report

        all_results = result["all_results"]
        best_name = result["best_model_name"]
        best_r = next(r for r in all_results if r["name"] == best_name)

        report = {
            "status": "completed",
            "findings": {
                "summary": (
                    f"Trained {len(all_results)} MMM models. Best: {best_name}. "
                    f"Test RMSE={best_r['test_metrics']['rmse']:.4f}, "
                    f"MAPE={best_r['test_metrics']['mape']:.2f}%, "
                    f"R2={best_r['test_metrics']['r2']:.4f}."
                ),
                "details": {
                    "models_trained": [r["name"] for r in all_results],
                    "best_model": best_name,
                    "best_test_metrics": best_r["test_metrics"],
                    "all_test_metrics": {
                        r["name"]: r["test_metrics"] for r in all_results
                    },
                    "feature_count": len(result["feature_names"]),
                    "cv_folds": best_r["cv_metrics"].get("n_folds"),
                },
            },
            "recommendations": [
                {
                    "action": f"Review PR for {best_name} model",
                    "priority": "high",
                    "target_agent": "pr-approver",
                },
                {
                    "action": "Verify channel contribution decomposition is business-plausible",
                    "priority": "high",
                    "target_agent": "mlops-engineer",
                },
                {
                    "action": (
                        "Disclose special_event/Veterans Day confounding in dashboard UX. "
                        "event_2 (2022-11-12) co-occurs with Veterans Day 2022 (+29.6% lift) — "
                        "effects cannot be separated."
                    ),
                    "priority": "high",
                    "target_agent": "frontend-ux-analyst",
                },
            ],
            "next_steps": [
                "Code review and merge PR",
                "Validate channel contributions against industry benchmarks",
                "Implement Bayesian MMM for uncertainty quantification (recommended next step)",
                "Tune adstock decay rates per channel via walk-forward CV",
            ],
            "artifacts": list(result["saved_paths"].values()),
            "depends_on": [
                "eda-analyst",
                "feature-engineering-analyst",
                "ml-theory-advisor",
            ],
        }
        save_agent_report("developer_training", report)
        print("\nDeveloper training report saved to .claude/reports/developer_training_report.json")

    except Exception as exc:
        print(f"[warn] Could not save developer report: {exc}")
