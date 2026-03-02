"""
MMM Model Evaluation Pipeline
==============================
Comprehensive evaluation of the best trained model (Tuned Ridge, alpha=0.1)
with visualisations, diagnostics, and a full evaluation report.

Visualisations produced (saved to reports/):
    actual_vs_predicted.png         — dual line chart, train/test separation
    residual_analysis.png           — residuals over time, distribution, Q-Q plot
    feature_importance.png          — top-20 features by |coefficient|
    channel_contributions.png       — stacked area chart of channel contributions
    model_comparison.png            — grouped bar chart across all models / metrics
    walk_forward_cv.png             — fold-by-fold CV performance

Diagnostics computed:
    - Durbin-Watson statistic (residual autocorrelation)
    - Shapiro-Wilk normality test on residuals
    - MAPE by quarter (seasonal bias check)

Reports saved:
    reports/evaluation_report.json
    reports/evaluation_report.md

Design constraints:
    - Walk-forward CV only — never random k-fold (y lag-1 autocorr=0.76)
    - StandardScaler already fitted on training data only (no leakage)
    - special_event coefficient estimated from n=3; event_2 confounded with
      Veterans Day 2022 — flagged in report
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import scipy.stats as stats

# ---------------------------------------------------------------------------
# Project path setup
# ---------------------------------------------------------------------------

_SRC_DIR = Path(__file__).parent
_PROJECT_ROOT = _SRC_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.processing import (
    run_pipeline,
    make_walk_forward_cv_splits,
    PRIMARY_FEATURE_SET,
    PROCESSED_DIR,
    RAW_DATA_PATH,
)
from src.model import (
    compute_metrics,
    _mape,
    CHANNEL_FEATURES,
    CHANNEL_NAMES,
    _wf_cv_score,
    MODELS_DIR,
    REPORTS_DIR,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BEST_MODEL_PATH = _PROJECT_ROOT / "models" / "best_model.joblib"
REPORTS_OUT_DIR = _PROJECT_ROOT / "reports"
CLAUDE_REPORTS_DIR = _PROJECT_ROOT / ".claude" / "reports"

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

PALETTE = {
    "train": "#2563EB",       # blue
    "test": "#DC2626",        # red
    "pred_train": "#93C5FD",  # light blue
    "pred_test": "#FCA5A5",   # light red
    "zero": "#6B7280",        # grey
    "residual": "#7C3AED",    # purple
    "normal": "#10B981",      # green
    "channels": [
        "#2563EB", "#DC2626", "#10B981", "#F59E0B",
        "#7C3AED", "#EC4899", "#06B6D4", "#84CC16",
    ],
}


# ---------------------------------------------------------------------------
# Durbin-Watson statistic
# ---------------------------------------------------------------------------

def durbin_watson(residuals: np.ndarray) -> float:
    """
    Compute the Durbin-Watson statistic to test for autocorrelation in residuals.

    DW ~ 2 means no autocorrelation; DW < 2 positive; DW > 2 negative.

    Args:
        residuals: Array of model residuals (y_true - y_pred).

    Returns:
        Durbin-Watson statistic (float).
    """
    diff = np.diff(residuals)
    dw = float(np.sum(diff ** 2) / np.sum(residuals ** 2))
    return dw


# ---------------------------------------------------------------------------
# MAPE by quarter
# ---------------------------------------------------------------------------

def mape_by_quarter(
    y_true: pd.Series,
    y_pred: np.ndarray,
    index: pd.DatetimeIndex,
) -> dict:
    """
    Compute MAPE broken down by calendar quarter to detect seasonal bias.

    Args:
        y_true:  Actual target values (pd.Series with DatetimeIndex).
        y_pred:  Predicted values (numpy array, same length).
        index:   DatetimeIndex aligned with y_true / y_pred.

    Returns:
        Dict mapping 'YYYY-QN' -> mape value.
    """
    df = pd.DataFrame(
        {"y_true": y_true.values, "y_pred": y_pred},
        index=index,
    )
    df["quarter"] = df.index.to_period("Q").astype(str)
    result = {}
    for q, grp in df.groupby("quarter"):
        mask = np.abs(grp["y_true"]) > 1e-8
        if mask.sum() > 0:
            mape_val = float(
                np.mean(
                    np.abs(
                        (grp.loc[mask, "y_true"] - grp.loc[mask, "y_pred"])
                        / grp.loc[mask, "y_true"]
                    )
                )
                * 100.0
            )
            result[str(q)] = round(mape_val, 4)
    return result


# ---------------------------------------------------------------------------
# Walk-forward CV re-computation for the best model
# ---------------------------------------------------------------------------

def recompute_wf_cv(
    model_alpha: float,
    X_train_scaled: np.ndarray,
    y_train: np.ndarray,
    cv_splits: list,
    train_index: pd.DatetimeIndex,
) -> dict:
    """
    Re-run walk-forward CV for the best Ridge model to obtain per-fold results.

    Args:
        model_alpha:     Ridge alpha value.
        X_train_scaled:  Scaled training features.
        y_train:         Training target array.
        cv_splits:       Walk-forward CV folds.
        train_index:     DatetimeIndex aligned with X_train_scaled.

    Returns:
        Dict with fold_rmse, fold_mape, fold_r2, mean_rmse, std_rmse,
        mean_mape, std_mape, n_folds.
    """
    from sklearn.linear_model import Ridge

    return _wf_cv_score(
        Ridge,
        {"alpha": model_alpha, "fit_intercept": True},
        X_train_scaled,
        y_train,
        cv_splits,
        train_index,
    )


# ---------------------------------------------------------------------------
# Visualisation helpers — all return Path to saved PNG
# ---------------------------------------------------------------------------

def plot_actual_vs_predicted(
    y_train: pd.Series,
    y_pred_train: np.ndarray,
    y_test: pd.Series,
    y_pred_test: np.ndarray,
    train_index: pd.DatetimeIndex,
    test_index: pd.DatetimeIndex,
    out_dir: Path,
) -> Path:
    """
    Dual line chart: Actual vs Predicted over the full time horizon.

    A vertical dashed line separates the train and test periods.
    Both actual and predicted series are plotted for each period.

    Returns:
        Path to saved PNG file.
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    # Full series
    all_dates = list(train_index) + list(test_index)
    actual_all = np.concatenate([y_train.values, y_test.values])
    pred_all = np.concatenate([y_pred_train, y_pred_test])

    ax.plot(train_index, y_train.values, color=PALETTE["train"],
            lw=1.5, label="Actual (train)", alpha=0.9)
    ax.plot(test_index, y_test.values, color=PALETTE["test"],
            lw=1.5, label="Actual (test)", alpha=0.9)
    ax.plot(train_index, y_pred_train, color=PALETTE["pred_train"],
            lw=1.5, linestyle="--", label="Predicted (train)", alpha=0.85)
    ax.plot(test_index, y_pred_test, color=PALETTE["pred_test"],
            lw=1.5, linestyle="--", label="Predicted (test)", alpha=0.85)

    # Train/test separation line
    split_date = test_index[0]
    ax.axvline(x=split_date, color="black", lw=1.2, linestyle=":", alpha=0.6,
               label=f"Train/Test split ({split_date.date()})")

    ax.set_title("Actual vs Predicted — Tuned Ridge (alpha=0.1)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue (normalised)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = out_dir / "actual_vs_predicted.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_residual_analysis(
    y_train: pd.Series,
    y_pred_train: np.ndarray,
    y_test: pd.Series,
    y_pred_test: np.ndarray,
    train_index: pd.DatetimeIndex,
    test_index: pd.DatetimeIndex,
    out_dir: Path,
) -> Path:
    """
    Three-panel residual analysis:
      (1) Residuals over time (train + test)
      (2) Residual histogram with normal distribution overlay
      (3) Q-Q plot

    Returns:
        Path to saved PNG file.
    """
    res_train = y_train.values - y_pred_train
    res_test = y_test.values - y_pred_test
    all_res = np.concatenate([res_train, res_test])
    all_dates = list(train_index) + list(test_index)

    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # --- Panel 1: Residuals over time ---
    ax1 = fig.add_subplot(gs[0, :])
    ax1.scatter(train_index, res_train, color=PALETTE["train"],
                s=18, alpha=0.7, label="Residuals (train)", zorder=3)
    ax1.scatter(test_index, res_test, color=PALETTE["test"],
                s=18, alpha=0.7, label="Residuals (test)", zorder=3)
    ax1.axhline(0, color=PALETTE["zero"], lw=1.0, linestyle="--", alpha=0.7)
    ax1.axvline(x=test_index[0], color="black", lw=1.0, linestyle=":",
                alpha=0.5, label=f"Train/Test split ({test_index[0].date()})")
    ax1.set_title("Residuals over Time", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Residual (actual - predicted)")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # --- Panel 2: Residual distribution ---
    ax2 = fig.add_subplot(gs[1, 0])
    n_bins = min(30, max(10, len(all_res) // 5))
    ax2.hist(all_res, bins=n_bins, color=PALETTE["residual"],
             alpha=0.65, density=True, label="Residuals", edgecolor="white", lw=0.5)
    # Normal overlay
    mu, sigma = float(np.mean(all_res)), float(np.std(all_res))
    x_range = np.linspace(all_res.min(), all_res.max(), 200)
    ax2.plot(x_range, stats.norm.pdf(x_range, mu, sigma),
             color=PALETTE["normal"], lw=2.0, label=f"N({mu:.3f}, {sigma:.3f})")
    ax2.set_title("Residual Distribution", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Residual")
    ax2.set_ylabel("Density")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    # --- Panel 3: Q-Q plot ---
    ax3 = fig.add_subplot(gs[1, 1])
    (osm, osr), (slope, intercept, r) = stats.probplot(all_res, dist="norm")
    ax3.scatter(osm, osr, color=PALETTE["residual"], s=18, alpha=0.7,
                label="Residuals", zorder=3)
    x_line = np.array([min(osm), max(osm)])
    ax3.plot(x_line, slope * x_line + intercept, color=PALETTE["normal"],
             lw=2.0, label=f"Normal (r={r:.3f})")
    ax3.set_title("Q-Q Plot (Normality Check)", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Theoretical Quantiles")
    ax3.set_ylabel("Sample Quantiles")
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)

    fig.suptitle("Residual Analysis — Tuned Ridge (alpha=0.1)", fontsize=13,
                 fontweight="bold", y=1.01)
    fig.tight_layout()

    out_path = out_dir / "residual_analysis.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_feature_importance(
    model: Any,
    feature_names: list[str],
    out_dir: Path,
    top_n: int = 20,
) -> Path:
    """
    Horizontal bar chart of top N features by absolute coefficient.

    Positive coefficients are shown in blue; negative in red.

    Returns:
        Path to saved PNG file.
    """
    coefs = model.coef_.flatten()
    abs_coefs = np.abs(coefs)
    sorted_idx = np.argsort(abs_coefs)[::-1][:top_n]

    features = [feature_names[i] for i in sorted_idx]
    values = [coefs[i] for i in sorted_idx]
    colors = [PALETTE["train"] if v >= 0 else PALETTE["test"] for v in values]

    # Plot in ascending order so highest bar is at top
    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.4)))
    y_pos = np.arange(len(features))
    bars = ax.barh(y_pos, values[::-1], color=colors[::-1],
                   edgecolor="white", height=0.7, alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features[::-1], fontsize=9)
    ax.axvline(0, color=PALETTE["zero"], lw=1.0, linestyle="--", alpha=0.6)

    # Value labels
    for bar, val in zip(bars, values[::-1]):
        x_offset = 0.005 * (1 if val >= 0 else -1)
        ax.text(val + x_offset, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", ha="left" if val >= 0 else "right",
                fontsize=7.5, color="black")

    legend_patches = [
        Patch(color=PALETTE["train"], label="Positive coefficient"),
        Patch(color=PALETTE["test"], label="Negative coefficient"),
    ]
    ax.legend(handles=legend_patches, fontsize=9, loc="lower right")
    ax.set_title(f"Feature Importance — Top {top_n} by |Coefficient|\nTuned Ridge (alpha=0.1)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Coefficient value")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()

    out_path = out_dir / "feature_importance.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_channel_contributions(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    feature_names: list[str],
    train_index: pd.DatetimeIndex,
    test_index: pd.DatetimeIndex,
    out_dir: Path,
) -> Path:
    """
    Stacked area chart showing each media channel's contribution over time.

    Contributions = coefficient * feature_value (in scaled space).
    Only channels present in the feature set are shown.

    Returns:
        Path to saved PNG file.
    """
    coefs = model.coef_.flatten()

    contrib_train = {}
    contrib_test = {}

    for ch_feat, ch_name in zip(CHANNEL_FEATURES, CHANNEL_NAMES):
        if ch_feat in feature_names:
            idx = feature_names.index(ch_feat)
            coef = coefs[idx]
            if ch_feat in X_train.columns:
                contrib_train[ch_name] = coef * X_train[ch_feat].values
            if ch_feat in X_test.columns:
                contrib_test[ch_name] = coef * X_test[ch_feat].values

    if not contrib_train:
        # Fallback: empty chart with note
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.text(0.5, 0.5, "No channel features found in model",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)
        out_path = out_dir / "channel_contributions.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out_path

    channels = list(contrib_train.keys())
    n_ch = len(channels)
    colors = PALETTE["channels"][:n_ch]

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=False)

    for ax, (period_contrib, period_index, label) in zip(
        axes,
        [
            (contrib_train, train_index, "Train"),
            (contrib_test, test_index, "Test"),
        ],
    ):
        stacked = np.array([period_contrib[ch] for ch in channels])
        # Separate positive and negative stacks
        pos = np.where(stacked > 0, stacked, 0)
        neg = np.where(stacked < 0, stacked, 0)

        bottoms_pos = np.zeros(stacked.shape[1])
        bottoms_neg = np.zeros(stacked.shape[1])

        for i, (ch, color) in enumerate(zip(channels, colors)):
            ax.fill_between(
                period_index,
                bottoms_pos,
                bottoms_pos + pos[i],
                color=color,
                alpha=0.75,
                label=ch.capitalize() if label == "Train" else "_nolegend_",
            )
            bottoms_pos += pos[i]

            ax.fill_between(
                period_index,
                bottoms_neg,
                bottoms_neg + neg[i],
                color=color,
                alpha=0.75,
            )
            bottoms_neg += neg[i]

        ax.axhline(0, color=PALETTE["zero"], lw=0.8, linestyle="--", alpha=0.5)
        ax.set_title(f"Channel Contributions — {label} Period", fontsize=11,
                     fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Contribution to Revenue (normalised)")
        ax.grid(True, alpha=0.25)

    # Single legend on top axis
    axes[0].legend(loc="upper left", fontsize=8.5, ncol=min(4, n_ch))

    fig.suptitle("Media Channel Contribution Decomposition — Tuned Ridge (alpha=0.1)\n"
                 "Note: Contributions in normalised units; back-transformation required for ROI",
                 fontsize=11, fontweight="bold", y=1.01)
    fig.tight_layout()

    out_path = out_dir / "channel_contributions.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison(
    model_comparison_path: Path,
    out_dir: Path,
) -> Path:
    """
    Grouped bar chart comparing all models across RMSE, MAPE, and R2 metrics.

    Reads from reports/model_comparison.json produced during training.

    Returns:
        Path to saved PNG file.
    """
    with open(model_comparison_path) as f:
        comparison = json.load(f)

    models_data = comparison.get("models", [])
    if not models_data:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No model comparison data found",
                ha="center", va="center", transform=ax.transAxes)
        out_path = out_dir / "model_comparison.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    model_names = [m["model"].replace("_", " ").title() for m in models_data]
    test_rmse = [m["test"]["rmse"] for m in models_data]
    test_mape = [m["test"]["mape"] for m in models_data]
    test_r2 = [m["test"]["r2"] for m in models_data]
    cv_rmse = [m["cv_mean_rmse"] for m in models_data]
    is_best = [m.get("is_best", False) for m in models_data]

    x = np.arange(len(model_names))
    bar_width = 0.2

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    metric_configs = [
        (axes[0], test_rmse, "Test RMSE", "lower is better", PALETTE["train"]),
        (axes[1], test_mape, "Test MAPE (%)", "lower is better", PALETTE["residual"]),
        (axes[2], test_r2, "Test R\u00b2", "higher is better", PALETTE["normal"]),
    ]

    for ax, values, title, subtitle, color in metric_configs:
        bar_colors = [
            "#F59E0B" if best else color
            for best, color in zip(is_best, [color] * len(is_best))
        ]
        bars = ax.bar(x, values, color=bar_colors, width=0.6,
                      edgecolor="white", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=20, ha="right", fontsize=9)
        ax.set_title(f"{title}\n({subtitle})", fontsize=11, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

        # Value labels
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005 * (max(values) - min(values) + 1e-8),
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

    # Legend: best model highlight
    legend_patches = [
        Patch(color="#F59E0B", label="Best model (Tuned Ridge)"),
        Patch(color=PALETTE["train"], label="Other models"),
    ]
    fig.legend(handles=legend_patches, loc="upper center",
               bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=9)
    fig.suptitle("Model Comparison — All Models on Test Set", fontsize=13,
                 fontweight="bold", y=1.05)
    fig.tight_layout()

    out_path = out_dir / "model_comparison.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_walk_forward_cv(
    cv_results: dict,
    out_dir: Path,
) -> Path:
    """
    Fold-by-fold walk-forward CV performance visualisation.

    Two sub-plots:
      (1) RMSE per fold with mean ± std band
      (2) MAPE per fold with mean ± std band

    Returns:
        Path to saved PNG file.
    """
    fold_rmse = cv_results.get("fold_rmse", [])
    fold_mape = cv_results.get("fold_mape", [])
    n_folds = len(fold_rmse)

    if n_folds == 0:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No CV results available",
                ha="center", va="center", transform=ax.transAxes)
        out_path = out_dir / "walk_forward_cv.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    folds = np.arange(1, n_folds + 1)
    mean_rmse = cv_results.get("mean_rmse", float("nan"))
    std_rmse = cv_results.get("std_rmse", float("nan"))
    mean_mape = cv_results.get("mean_mape", float("nan"))
    std_mape = cv_results.get("std_mape", float("nan"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # --- RMSE per fold ---
    ax1.bar(folds, fold_rmse, color=PALETTE["train"], alpha=0.8,
            width=0.6, edgecolor="white")
    ax1.axhline(mean_rmse, color=PALETTE["test"], lw=2.0, linestyle="--",
                label=f"Mean = {mean_rmse:.4f}")
    ax1.fill_between(
        [folds[0] - 0.5, folds[-1] + 0.5],
        [mean_rmse - std_rmse] * 2,
        [mean_rmse + std_rmse] * 2,
        color=PALETTE["test"], alpha=0.12, label=f"± 1 std ({std_rmse:.4f})",
    )
    for fold, val in zip(folds, fold_rmse):
        ax1.text(fold, val + 0.005, f"{val:.3f}", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold")
    ax1.set_xticks(folds)
    ax1.set_xticklabels([f"Fold {i}" for i in folds], fontsize=9)
    ax1.set_title("Walk-Forward CV — RMSE per Fold", fontsize=12, fontweight="bold")
    ax1.set_ylabel("RMSE")
    ax1.legend(fontsize=9)
    ax1.grid(True, axis="y", alpha=0.3)

    # --- MAPE per fold ---
    ax2.bar(folds, fold_mape, color=PALETTE["residual"], alpha=0.8,
            width=0.6, edgecolor="white")
    ax2.axhline(mean_mape, color=PALETTE["test"], lw=2.0, linestyle="--",
                label=f"Mean = {mean_mape:.2f}%")
    ax2.fill_between(
        [folds[0] - 0.5, folds[-1] + 0.5],
        [mean_mape - std_mape] * 2,
        [mean_mape + std_mape] * 2,
        color=PALETTE["test"], alpha=0.12, label=f"± 1 std ({std_mape:.2f}%)",
    )
    for fold, val in zip(folds, fold_mape):
        ax2.text(fold, val + 0.05, f"{val:.1f}%", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold")
    ax2.set_xticks(folds)
    ax2.set_xticklabels([f"Fold {i}" for i in folds], fontsize=9)
    ax2.set_title("Walk-Forward CV — MAPE per Fold", fontsize=12, fontweight="bold")
    ax2.set_ylabel("MAPE (%)")
    ax2.legend(fontsize=9)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Walk-Forward Expanding-Window CV — Tuned Ridge (alpha=0.1)\n"
                 "7 folds, min 52-week initial, 13-week step",
                 fontsize=11, fontweight="bold", y=1.02)
    fig.tight_layout()

    out_path = out_dir / "walk_forward_cv.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _build_evaluation_report(
    train_metrics: dict,
    test_metrics: dict,
    cv_results: dict,
    diagnostics: dict,
    mape_by_q: dict,
    model_alpha: float,
    n_features: int,
    feature_names: list[str],
    train_period: dict,
    test_period: dict,
    visualisation_paths: list[str],
    model_comparison_path: Path,
) -> dict:
    """
    Build the comprehensive JSON evaluation report dictionary.
    """
    # Load full model comparison for context
    model_comparison = {}
    if model_comparison_path.exists():
        with open(model_comparison_path) as f:
            model_comparison = json.load(f)

    return {
        "generated_at": datetime.now().isoformat(),
        "best_model": "tuned_ridge",
        "hyperparameters": {"alpha": model_alpha},
        "train_period": train_period,
        "test_period": test_period,
        "n_features": n_features,
        "metrics": {
            "train": train_metrics,
            "test": test_metrics,
            "cv": {
                "mean_rmse": cv_results.get("mean_rmse"),
                "std_rmse": cv_results.get("std_rmse"),
                "mean_mape": cv_results.get("mean_mape"),
                "std_mape": cv_results.get("std_mape"),
                "n_folds": cv_results.get("n_folds"),
                "fold_rmse": cv_results.get("fold_rmse"),
                "fold_mape": cv_results.get("fold_mape"),
                "fold_r2": cv_results.get("fold_r2"),
            },
        },
        "diagnostics": diagnostics,
        "mape_by_quarter": mape_by_q,
        "visualisations": visualisation_paths,
        "model_comparison_summary": {
            m["model"]: {
                "test_rmse": m["test"]["rmse"],
                "test_mape": m["test"]["mape"],
                "test_r2": m["test"]["r2"],
                "cv_mean_rmse": m["cv_mean_rmse"],
                "is_best": m.get("is_best", False),
            }
            for m in model_comparison.get("models", [])
        },
        "methodology": {
            "split": "75/25 chronological (train: 2021-01-02 to 2023-09-30, "
                     "test: 2023-10-07 to 2024-08-31)",
            "cv": "Expanding walk-forward temporal CV, 7 folds, "
                  "52-week min initial, 13-week step",
            "feature_set": "PRIMARY_FEATURE_SET (adstock + Hill saturation, 64 features)",
            "scaling": "StandardScaler fit on train only (no leakage)",
        },
        "limitations": [
            "special_event coefficient estimated from n=3 observations; "
            "event_2 (2022-11-12) confounded with Veterans Day 2022 (+29.6% lift).",
            "Individual Facebook/Youtube coefficients unstable (VIF=18.4); "
            "total_digital_spend aggregate is more reliable.",
            "Data normalisation scope unconfirmed; ROI requires back-transformation "
            "to original spend units.",
            "Gradient Boosting cannot extrapolate beyond training spend levels — "
            "not valid for budget scenarios outside training range.",
            "Bayesian MMM recommended as next step for uncertainty quantification.",
        ],
    }


def _build_markdown_report(report: dict) -> str:
    """
    Convert the evaluation report dict into a Markdown document.
    """
    lines = [
        "# MMM Model Evaluation Report",
        "",
        f"**Generated:** {report['generated_at']}",
        f"**Best Model:** {report['best_model']} (alpha={report['hyperparameters']['alpha']})",
        "",
        "---",
        "",
        "## 1. Data Split",
        "",
        f"| Period | Start | End |",
        f"|--------|-------|-----|",
        f"| Train | {report['train_period']['start']} | {report['train_period']['end']} |",
        f"| Test  | {report['test_period']['start']}  | {report['test_period']['end']}  |",
        "",
        f"- **Features:** {report['n_features']}",
        f"- **Methodology:** {report['methodology']['split']}",
        f"- **CV:** {report['methodology']['cv']}",
        "",
        "---",
        "",
        "## 2. Performance Metrics",
        "",
        "### Train Set",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]

    for k, v in report["metrics"]["train"].items():
        lines.append(f"| {k.upper()} | {v:.4f} |")

    lines += [
        "",
        "### Test Set",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]
    for k, v in report["metrics"]["test"].items():
        lines.append(f"| {k.upper()} | {v:.4f} |")

    cv = report["metrics"]["cv"]
    lines += [
        "",
        "### Walk-Forward CV",
        "",
        f"| Metric | Mean | Std |",
        f"|--------|------|-----|",
        f"| RMSE | {cv.get('mean_rmse', 'N/A'):.4f} | {cv.get('std_rmse', 'N/A'):.4f} |",
        f"| MAPE (%) | {cv.get('mean_mape', 'N/A'):.2f} | {cv.get('std_mape', 'N/A'):.2f} |",
        f"| Folds | {cv.get('n_folds', 'N/A')} | — |",
        "",
        "---",
        "",
        "## 3. Diagnostics",
        "",
        "| Diagnostic | Value | Interpretation |",
        "|------------|-------|----------------|",
    ]

    diag = report["diagnostics"]
    dw = diag.get("durbin_watson", "N/A")
    dw_interp = ("No autocorrelation" if 1.5 < dw < 2.5
                 else "Positive autocorrelation" if dw <= 1.5
                 else "Negative autocorrelation") if isinstance(dw, float) else "N/A"
    lines.append(f"| Durbin-Watson | {dw:.4f} | {dw_interp} |")

    sw = diag.get("shapiro_wilk", {})
    sw_stat = sw.get("statistic", "N/A")
    sw_p = sw.get("p_value", "N/A")
    sw_normal = "Normal (p > 0.05)" if isinstance(sw_p, float) and sw_p > 0.05 else "Non-normal (p ≤ 0.05)"
    if isinstance(sw_stat, float):
        lines.append(f"| Shapiro-Wilk | stat={sw_stat:.4f}, p={sw_p:.4f} | {sw_normal} |")
    else:
        lines.append(f"| Shapiro-Wilk | {sw_stat} | N/A |")

    lines += [
        "",
        "---",
        "",
        "## 4. MAPE by Quarter (Seasonal Bias Check)",
        "",
        "| Quarter | MAPE (%) |",
        "|---------|----------|",
    ]
    for q, mape_val in sorted(report.get("mape_by_quarter", {}).items()):
        lines.append(f"| {q} | {mape_val:.2f}% |")

    lines += [
        "",
        "---",
        "",
        "## 5. Model Comparison",
        "",
        "| Model | Test RMSE | Test MAPE (%) | Test R² | CV RMSE | Best |",
        "|-------|-----------|---------------|---------|---------|------|",
    ]
    for model_name, m in report.get("model_comparison_summary", {}).items():
        best_str = "Yes" if m.get("is_best") else ""
        lines.append(
            f"| {model_name} | {m['test_rmse']:.4f} | "
            f"{m['test_mape']:.2f} | {m['test_r2']:.4f} | "
            f"{m['cv_mean_rmse']:.4f} | {best_str} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 6. Visualisations",
        "",
    ]
    for viz_path in report.get("visualisations", []):
        filename = Path(viz_path).name
        lines.append(f"- `{filename}`")

    lines += [
        "",
        "---",
        "",
        "## 7. Limitations",
        "",
    ]
    for lim in report.get("limitations", []):
        lines.append(f"- {lim}")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_evaluation(
    raw_data_path: str | Path | None = None,
    model_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict:
    """
    Run the complete model evaluation pipeline.

    Steps:
        1. Load best model from models/best_model.joblib
        2. Re-run processing pipeline to get train/test data
        3. Generate predictions on train and test sets
        4. Produce 6 visualisations saved as PNGs to reports/
        5. Compute diagnostics: Durbin-Watson, Shapiro-Wilk, MAPE by quarter
        6. Save evaluation_report.json and evaluation_report.md to reports/
        7. Save developer_evaluation_report.json to .claude/reports/

    Args:
        raw_data_path: Path to raw CSV. Defaults to data_mmm(in).csv.
        model_path:    Path to best_model.joblib. Defaults to models/best_model.joblib.
        out_dir:       Directory to save PNGs and reports. Defaults to reports/.
        verbose:       If True, print progress to stdout.

    Returns:
        Dict with evaluation results, metrics, diagnostics, and paths.
    """

    def log(msg: str):
        if verbose:
            print(f"[evaluate] {msg}")

    # --- Resolve paths ---
    if raw_data_path is None:
        raw_data_path = RAW_DATA_PATH
    if model_path is None:
        model_path = BEST_MODEL_PATH
    if out_dir is None:
        out_dir = REPORTS_OUT_DIR
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Load best model ---
    log(f"Loading best model from {model_path} ...")
    model = joblib.load(model_path)
    model_alpha = float(model.alpha) if hasattr(model, "alpha") else 0.1
    log(f"  Loaded: {type(model).__name__} (alpha={model_alpha})")

    # --- 2. Run processing pipeline ---
    log("Running processing pipeline ...")
    artifacts = run_pipeline(
        raw_data_path=raw_data_path,
        verbose=False,
        save=False,
    )

    X_train_scaled = artifacts["X_train_scaled"]
    X_test_scaled = artifacts["X_test_scaled"]
    y_train = artifacts["y_train"]
    y_test = artifacts["y_test"]
    X_train = artifacts["X_train"]
    X_test = artifacts["X_test"]
    feature_names = artifacts["feature_names"]
    train_index = artifacts["train_index"]
    test_index = artifacts["test_index"]
    cv_splits = artifacts["cv_splits"]

    log(f"  Train: {X_train_scaled.shape}, Test: {X_test_scaled.shape}")
    log(f"  Features: {len(feature_names)}, CV folds: {len(cv_splits)}")

    # --- 3. Generate predictions ---
    log("Generating predictions ...")
    y_pred_train = model.predict(X_train_scaled)
    y_pred_test = model.predict(X_test_scaled)

    train_metrics = compute_metrics(y_train.values, y_pred_train)
    test_metrics = compute_metrics(y_test.values, y_pred_test)

    log(f"  Train: RMSE={train_metrics['rmse']:.4f} MAPE={train_metrics['mape']:.2f}% R2={train_metrics['r2']:.4f}")
    log(f"  Test:  RMSE={test_metrics['rmse']:.4f} MAPE={test_metrics['mape']:.2f}% R2={test_metrics['r2']:.4f}")

    # --- 4. Walk-forward CV ---
    log("Re-computing walk-forward CV ...")
    cv_results = recompute_wf_cv(
        model_alpha, X_train_scaled, y_train.values, cv_splits, train_index
    )
    log(f"  CV mean RMSE={cv_results['mean_rmse']:.4f} (std={cv_results['std_rmse']:.4f})")
    log(f"  CV mean MAPE={cv_results['mean_mape']:.2f}% (std={cv_results['std_mape']:.2f}%)")
    log(f"  Folds: {cv_results['n_folds']}")

    # --- 5. Diagnostics ---
    log("Computing diagnostics ...")
    res_train = y_train.values - y_pred_train
    res_test = y_test.values - y_pred_test
    all_res = np.concatenate([res_train, res_test])

    dw_stat = durbin_watson(all_res)
    log(f"  Durbin-Watson: {dw_stat:.4f}")

    sw_stat, sw_p = stats.shapiro(all_res)
    log(f"  Shapiro-Wilk: stat={sw_stat:.4f}, p={sw_p:.4f}")

    mape_q_train = mape_by_quarter(y_train, y_pred_train, train_index)
    mape_q_test = mape_by_quarter(y_test, y_pred_test, test_index)
    mape_q_all = {**mape_q_train, **mape_q_test}
    log(f"  MAPE by quarter: {mape_q_all}")

    diagnostics = {
        "durbin_watson": round(dw_stat, 6),
        "durbin_watson_interpretation": (
            "No significant autocorrelation (1.5 < DW < 2.5)"
            if 1.5 < dw_stat < 2.5
            else "Positive residual autocorrelation (DW <= 1.5)"
            if dw_stat <= 1.5
            else "Negative residual autocorrelation (DW >= 2.5)"
        ),
        "shapiro_wilk": {
            "statistic": round(float(sw_stat), 6),
            "p_value": round(float(sw_p), 6),
            "normal_at_0_05": bool(sw_p > 0.05),
        },
        "residual_mean": round(float(np.mean(all_res)), 6),
        "residual_std": round(float(np.std(all_res)), 6),
        "residual_max_abs": round(float(np.max(np.abs(all_res))), 6),
    }

    # --- 6. Visualisations ---
    log("Generating visualisations ...")
    model_comparison_path = out_dir / "model_comparison.json"
    if not model_comparison_path.exists():
        model_comparison_path = _PROJECT_ROOT / "reports" / "model_comparison.json"

    viz_paths = []

    log("  (1/6) Actual vs Predicted ...")
    p = plot_actual_vs_predicted(
        y_train, y_pred_train, y_test, y_pred_test,
        train_index, test_index, out_dir
    )
    viz_paths.append(str(p))

    log("  (2/6) Residual analysis ...")
    p = plot_residual_analysis(
        y_train, y_pred_train, y_test, y_pred_test,
        train_index, test_index, out_dir
    )
    viz_paths.append(str(p))

    log("  (3/6) Feature importance ...")
    p = plot_feature_importance(model, feature_names, out_dir, top_n=20)
    viz_paths.append(str(p))

    log("  (4/6) Channel contribution decomposition ...")
    p = plot_channel_contributions(
        model, X_train, X_test, feature_names,
        train_index, test_index, out_dir
    )
    viz_paths.append(str(p))

    log("  (5/6) Model comparison ...")
    p = plot_model_comparison(model_comparison_path, out_dir)
    viz_paths.append(str(p))

    log("  (6/6) Walk-forward CV results ...")
    p = plot_walk_forward_cv(cv_results, out_dir)
    viz_paths.append(str(p))

    # --- 7. Build and save reports ---
    train_period = {
        "start": str(train_index.min().date()),
        "end": str(train_index.max().date()),
        "n_weeks": int(len(train_index)),
    }
    test_period = {
        "start": str(test_index.min().date()),
        "end": str(test_index.max().date()),
        "n_weeks": int(len(test_index)),
    }

    eval_report = _build_evaluation_report(
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        cv_results=cv_results,
        diagnostics=diagnostics,
        mape_by_q=mape_q_all,
        model_alpha=model_alpha,
        n_features=len(feature_names),
        feature_names=feature_names,
        train_period=train_period,
        test_period=test_period,
        visualisation_paths=viz_paths,
        model_comparison_path=model_comparison_path,
    )

    # Save JSON report
    eval_json_path = out_dir / "evaluation_report.json"
    with open(eval_json_path, "w") as f:
        json.dump(eval_report, f, indent=2, default=str)
    log(f"  Evaluation JSON saved: {eval_json_path}")

    # Save Markdown report
    eval_md_path = out_dir / "evaluation_report.md"
    md_content = _build_markdown_report(eval_report)
    with open(eval_md_path, "w") as f:
        f.write(md_content)
    log(f"  Evaluation Markdown saved: {eval_md_path}")

    # --- 8. Save .claude/reports/developer_evaluation_report.json ---
    claude_reports_dir = _PROJECT_ROOT / ".claude" / "reports"
    claude_reports_dir.mkdir(parents=True, exist_ok=True)

    agent_report = {
        "agent": "developer",
        "status": "completed",
        "timestamp": datetime.now().isoformat(),
        "metrics": {
            "train": train_metrics,
            "test": test_metrics,
            "cv_mean_rmse": cv_results.get("mean_rmse"),
            "cv_std_rmse": cv_results.get("std_rmse"),
            "cv_mean_mape": cv_results.get("mean_mape"),
            "cv_n_folds": cv_results.get("n_folds"),
        },
        "diagnostics": diagnostics,
        "mape_by_quarter": mape_q_all,
        "visualizations": [Path(p).name for p in viz_paths],
        "files_created": [
            str(p) for p in viz_paths
        ] + [str(eval_json_path), str(eval_md_path)],
        "findings": {
            "summary": (
                f"Comprehensive evaluation of Tuned Ridge (alpha={model_alpha}) completed. "
                f"Test RMSE={test_metrics['rmse']:.4f}, MAPE={test_metrics['mape']:.2f}%, "
                f"R2={test_metrics['r2']:.4f}. DW={dw_stat:.4f}. "
                f"Shapiro-Wilk p={sw_p:.4f}."
            ),
            "details": {
                "best_model": "tuned_ridge",
                "alpha": model_alpha,
                "train_period": train_period,
                "test_period": test_period,
                "n_features": len(feature_names),
                "cv_folds": cv_results.get("n_folds"),
            },
        },
        "recommendations": [
            {
                "action": "Review evaluation visualisations in reports/",
                "priority": "high",
                "target_agent": "pr-approver",
            },
            {
                "action": "Consider Bayesian MMM for uncertainty quantification",
                "priority": "medium",
                "target_agent": "ml-theory-advisor",
            },
        ],
        "next_steps": [
            "Code review and merge PR",
            "Back-transform coefficients to original spend units for ROI reporting",
            "Validate special_event coefficient with additional event data",
        ],
        "artifacts": viz_paths + [str(eval_json_path), str(eval_md_path)],
    }

    agent_report_path = claude_reports_dir / "developer_evaluation_report.json"
    with open(agent_report_path, "w") as f:
        json.dump(agent_report, f, indent=2, default=str)
    log(f"  Agent report saved: {agent_report_path}")

    log("Evaluation complete.")
    log(f"  Visualisations: {len(viz_paths)} PNG files in {out_dir}")
    log(f"  Reports: evaluation_report.json, evaluation_report.md")

    return {
        "eval_report": eval_report,
        "agent_report": agent_report,
        "viz_paths": viz_paths,
        "eval_json_path": str(eval_json_path),
        "eval_md_path": str(eval_md_path),
        "agent_report_path": str(agent_report_path),
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "diagnostics": diagnostics,
        "cv_results": cv_results,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = run_evaluation(verbose=True)
    print("\n=== Evaluation Summary ===")
    print(f"Test RMSE:  {results['test_metrics']['rmse']:.4f}")
    print(f"Test MAPE:  {results['test_metrics']['mape']:.2f}%")
    print(f"Test R²:    {results['test_metrics']['r2']:.4f}")
    print(f"DW stat:    {results['diagnostics']['durbin_watson']:.4f}")
    sw = results['diagnostics']['shapiro_wilk']
    print(f"SW p-value: {sw['p_value']:.4f} ({'normal' if sw['normal_at_0_05'] else 'non-normal'})")
    print(f"\nVisualisations:")
    for p in results['viz_paths']:
        print(f"  {Path(p).name}")
