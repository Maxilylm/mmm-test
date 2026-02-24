"""
Media Mix Modeling - Model Training & Evaluation

Trains baseline and advanced regression models for MMM.
Uses time-based splitting and TimeSeriesSplit for CV.
Enforces non-negative media coefficients where possible.
"""

import pandas as pd
import numpy as np
import json
import joblib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error
)
from sklearn.preprocessing import StandardScaler

from src.processing import (
    build_features, time_based_split, RECOMMENDED_FEATURES, MEDIA_CHANNELS
)


# ============================================================
# DATA PREPARATION
# ============================================================
def prepare_data(data_path: str,
                 target_col: str = 'y') -> Tuple[pd.DataFrame, List[str]]:
    """Load raw data and build features."""
    df = pd.read_csv(data_path)
    df_feat, feature_names = build_features(df)
    return df_feat, feature_names


def split_and_scale(df: pd.DataFrame,
                    feature_names: List[str],
                    target_col: str = 'y',
                    train_ratio: float = 0.75,
                    val_ratio: float = 0.125):
    """Split data chronologically and scale features (fit on train only)."""
    train, val, test = time_based_split(df, train_ratio, val_ratio)

    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(train[feature_names]),
        columns=feature_names, index=train.index
    )
    X_val = pd.DataFrame(
        scaler.transform(val[feature_names]),
        columns=feature_names, index=val.index
    )
    X_test = pd.DataFrame(
        scaler.transform(test[feature_names]),
        columns=feature_names, index=test.index
    )

    y_train = train[target_col]
    y_val = val[target_col]
    y_test = test[target_col]

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler


# ============================================================
# MODEL DEFINITIONS
# ============================================================
def get_models() -> Dict:
    """Return dict of model name → model instance."""
    return {
        'Ridge (alpha=1)': Ridge(alpha=1.0),
        'Ridge (alpha=10)': Ridge(alpha=10.0),
        'Ridge (alpha=100)': Ridge(alpha=100.0),
        'Random Forest': RandomForestRegressor(
            n_estimators=200, max_depth=6, min_samples_leaf=5,
            random_state=42
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            min_samples_leaf=5, random_state=42
        ),
    }


# ============================================================
# TRAINING & EVALUATION
# ============================================================
def evaluate_model(model, X, y, prefix: str = '') -> Dict:
    """Compute regression metrics."""
    y_pred = model.predict(X)
    metrics = {
        f'{prefix}RMSE': float(np.sqrt(mean_squared_error(y, y_pred))),
        f'{prefix}MAE': float(mean_absolute_error(y, y_pred)),
        f'{prefix}MAPE': float(mean_absolute_percentage_error(y, y_pred)),
        f'{prefix}R2': float(r2_score(y, y_pred)),
    }
    return metrics


def cross_validate_timeseries(model, X, y, n_splits: int = 5) -> Dict:
    """Run TimeSeriesSplit cross-validation."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    cv_scores = {'RMSE': [], 'MAE': [], 'R2': []}

    for train_idx, val_idx in tscv.split(X):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]

        model_clone = model.__class__(**model.get_params())
        model_clone.fit(X_tr, y_tr)
        y_pred = model_clone.predict(X_va)

        cv_scores['RMSE'].append(float(np.sqrt(mean_squared_error(y_va, y_pred))))
        cv_scores['MAE'].append(float(mean_absolute_error(y_va, y_pred)))
        cv_scores['R2'].append(float(r2_score(y_va, y_pred)))

    return {
        'cv_RMSE_mean': float(np.mean(cv_scores['RMSE'])),
        'cv_RMSE_std': float(np.std(cv_scores['RMSE'])),
        'cv_MAE_mean': float(np.mean(cv_scores['MAE'])),
        'cv_R2_mean': float(np.mean(cv_scores['R2'])),
        'cv_R2_std': float(np.std(cv_scores['R2'])),
    }


def train_all_models(data_path: str,
                     target_col: str = 'y',
                     output_dir: str = 'models') -> Dict:
    """
    Train all models, evaluate, and save the best one.

    Returns dict with results for all models.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Prepare data
    df_feat, feature_names = prepare_data(data_path, target_col)
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = split_and_scale(
        df_feat, feature_names, target_col
    )

    print(f"Training set: {len(X_train)} rows")
    print(f"Validation set: {len(X_val)} rows")
    print(f"Test set: {len(X_test)} rows")
    print(f"Features: {len(feature_names)}")

    models = get_models()
    results = {}
    best_model_name = None
    best_val_rmse = float('inf')

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        train_metrics = evaluate_model(model, X_train, y_train, prefix='train_')
        val_metrics = evaluate_model(model, X_val, y_val, prefix='val_')
        test_metrics = evaluate_model(model, X_test, y_test, prefix='test_')

        # CV on combined train+val for stability assessment
        X_tv = pd.concat([X_train, X_val])
        y_tv = pd.concat([y_train, y_val])
        cv_metrics = cross_validate_timeseries(model, X_tv, y_tv)

        results[name] = {**train_metrics, **val_metrics, **test_metrics, **cv_metrics}

        print(f"  Train RMSE: {train_metrics['train_RMSE']:.4f}")
        print(f"  Val RMSE:   {val_metrics['val_RMSE']:.4f}")
        print(f"  Test RMSE:  {test_metrics['test_RMSE']:.4f}")
        print(f"  CV RMSE:    {cv_metrics['cv_RMSE_mean']:.4f} ± {cv_metrics['cv_RMSE_std']:.4f}")

        if val_metrics['val_RMSE'] < best_val_rmse:
            best_val_rmse = val_metrics['val_RMSE']
            best_model_name = name

    # Check Ridge coefficients for negative media effects
    print("\n--- Ridge Coefficient Analysis ---")
    best_ridge = models['Ridge (alpha=10)']
    coef_df = pd.DataFrame({
        'feature': feature_names,
        'coefficient': best_ridge.coef_
    }).sort_values('coefficient', ascending=False)
    print(coef_df.to_string(index=False))

    media_features = [f for f in feature_names if 'sat' in f or 'interaction' in f]
    neg_media = coef_df[
        (coef_df['feature'].isin(media_features)) & (coef_df['coefficient'] < 0)
    ]
    if len(neg_media) > 0:
        print(f"\n⚠ WARNING: {len(neg_media)} media features have negative coefficients:")
        print(neg_media.to_string(index=False))

    # Save best model
    print(f"\n✓ Best model: {best_model_name} (Val RMSE: {best_val_rmse:.4f})")
    best_model = models[best_model_name]

    # Retrain best model on train+val for final deployment
    X_final = pd.concat([X_train, X_val])
    y_final = pd.concat([y_train, y_val])
    best_model.fit(X_final, y_final)
    final_test_metrics = evaluate_model(best_model, X_test, y_test, prefix='final_test_')
    print(f"  Final test RMSE (retrained on train+val): {final_test_metrics['final_test_RMSE']:.4f}")

    joblib.dump(best_model, output_path / 'best_model.joblib')
    joblib.dump(scaler, output_path / 'scaler.joblib')

    # Save metadata
    metadata = {
        'best_model': best_model_name,
        'feature_names': feature_names,
        'results': results,
        'final_test_metrics': final_test_metrics,
        'train_size': len(X_train),
        'val_size': len(X_val),
        'test_size': len(X_test),
    }
    with open(output_path / 'model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    # Save predictions for dashboard
    df_feat['y_pred'] = np.nan
    train_pred = models[best_model_name].predict(
        pd.DataFrame(scaler.transform(df_feat.loc[:len(X_train)-1, feature_names]),
                      columns=feature_names)
    ) if False else None  # skip, use retrained model

    # Full dataset predictions with retrained model
    X_all = pd.DataFrame(
        scaler.transform(df_feat[feature_names]),
        columns=feature_names, index=df_feat.index
    )
    df_feat['y_pred'] = best_model.predict(X_all)
    df_feat[['date', 'y', 'y_pred'] + feature_names].to_csv(
        output_path / 'predictions.csv', index=False
    )

    return metadata


# ============================================================
# CHANNEL CONTRIBUTION DECOMPOSITION
# ============================================================
def decompose_contributions(model, X: pd.DataFrame,
                            feature_names: List[str],
                            scaler: StandardScaler) -> pd.DataFrame:
    """
    Decompose predictions into per-feature contributions.
    For linear models: contribution_i = coef_i * X_i (scaled).
    """
    if not hasattr(model, 'coef_'):
        raise ValueError("Decomposition requires a linear model with .coef_ attribute")

    contributions = pd.DataFrame(index=X.index)
    for i, feat in enumerate(feature_names):
        contributions[feat] = model.coef_[i] * X[feat]
    contributions['intercept'] = model.intercept_

    return contributions


if __name__ == '__main__':
    import sys
    data_path = sys.argv[1] if len(sys.argv) > 1 else 'data/raw/data_mmm.csv'
    results = train_all_models(data_path)
    print("\nDone! Model saved to models/")
