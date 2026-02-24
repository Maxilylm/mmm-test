"""
Media Mix Modeling - Evaluation & Visualization

Generates comprehensive evaluation plots: actual vs predicted,
residuals, feature importance, channel contributions, and model comparison.
"""

import pandas as pd
import numpy as np
import json
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from src.processing import (
    build_features, time_based_split, RECOMMENDED_FEATURES,
    MEDIA_CHANNELS, DEFAULT_ADSTOCK_DECAY, DEFAULT_HILL_PARAMS
)
from src.model import split_and_scale, evaluate_model


def generate_evaluation_plots(data_path: str = 'data/raw/data_mmm.csv',
                              model_dir: str = 'models',
                              output_dir: str = 'reports/figures'):
    """Generate all evaluation visualizations."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load model and data
    model = joblib.load(Path(model_dir) / 'best_model.joblib')
    scaler = joblib.load(Path(model_dir) / 'scaler.joblib')
    with open(Path(model_dir) / 'model_metadata.json') as f:
        metadata = json.load(f)

    feature_names = metadata['feature_names']
    df = pd.read_csv(data_path)
    df_feat, _ = build_features(df)

    # Split
    train, val, test = time_based_split(df_feat)
    train_end = len(train)
    val_end = train_end + len(val)

    # Predict
    X_all = pd.DataFrame(
        scaler.transform(df_feat[feature_names]),
        columns=feature_names, index=df_feat.index
    )
    df_feat['y_pred'] = model.predict(X_all)
    dates = pd.to_datetime(df_feat['date'])

    sns.set_style('whitegrid')
    plt.rcParams.update({'figure.dpi': 120, 'font.size': 11})

    # 1. Actual vs Predicted time series
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(dates, df_feat['y'], label='Actual', linewidth=1.5, color='#2c3e50')
    ax.plot(dates, df_feat['y_pred'], label='Predicted', linewidth=1.5,
            color='#e74c3c', alpha=0.8)
    ax.axvline(dates.iloc[train_end], color='gray', linestyle='--', alpha=0.7, label='Val start')
    ax.axvline(dates.iloc[val_end], color='gray', linestyle=':', alpha=0.7, label='Test start')
    ax.fill_between(dates.iloc[val_end:], df_feat['y'].iloc[val_end:],
                    df_feat['y_pred'].iloc[val_end:], alpha=0.2, color='#e74c3c')
    ax.set_title('MMM: Actual vs Predicted (Weekly)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel('y (Sales/Revenue)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path / 'actual_vs_predicted.png')
    plt.close(fig)

    # 2. Residual analysis
    residuals = df_feat['y'] - df_feat['y_pred']
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    axes[0].scatter(df_feat['y_pred'], residuals, alpha=0.5, s=20, color='#3498db')
    axes[0].axhline(0, color='red', linestyle='--')
    axes[0].set_title('Residuals vs Predicted')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Residual')

    axes[1].hist(residuals, bins=25, color='#3498db', alpha=0.7, edgecolor='white')
    axes[1].set_title('Residual Distribution')
    axes[1].set_xlabel('Residual')

    from scipy import stats
    stats.probplot(residuals, plot=axes[2])
    axes[2].set_title('Q-Q Plot')

    fig.suptitle('Residual Analysis', fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(output_path / 'residual_analysis.png', bbox_inches='tight')
    plt.close(fig)

    # 3. Feature importance (Ridge coefficients)
    if hasattr(model, 'coef_'):
        coef_df = pd.DataFrame({
            'feature': feature_names,
            'coefficient': model.coef_
        }).sort_values('coefficient', ascending=True)

        fig, ax = plt.subplots(figsize=(10, 8))
        colors = ['#e74c3c' if c < 0 else '#2ecc71' for c in coef_df['coefficient']]
        ax.barh(coef_df['feature'], coef_df['coefficient'], color=colors)
        ax.set_title('Ridge Regression Coefficients', fontsize=14, fontweight='bold')
        ax.set_xlabel('Coefficient Value')
        ax.axvline(0, color='black', linewidth=0.5)
        fig.tight_layout()
        fig.savefig(output_path / 'feature_importance.png')
        plt.close(fig)

    # 4. Channel contribution decomposition
    if hasattr(model, 'coef_'):
        media_features = [f for f in feature_names if 'sat' in f or 'interaction' in f]
        time_features = [f for f in feature_names if f in
                         ['trend', 'month_sin', 'month_cos', 'week_sin', 'week_cos',
                          'is_q4', 'is_summer']]
        holiday_features = [f for f in feature_names if f not in media_features + time_features]

        contributions = {}
        for i, feat in enumerate(feature_names):
            contributions[feat] = model.coef_[i] * X_all[feat].values

        # Aggregate by category
        media_contrib = sum(contributions[f] for f in media_features if f in contributions)
        time_contrib = sum(contributions[f] for f in time_features if f in contributions)
        holiday_contrib = sum(contributions[f] for f in holiday_features if f in contributions)
        baseline = np.full(len(df_feat), model.intercept_)

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.stackplot(dates,
                     baseline, time_contrib, media_contrib, holiday_contrib,
                     labels=['Baseline', 'Trend/Seasonality', 'Media', 'Holidays/Events'],
                     colors=['#95a5a6', '#3498db', '#e74c3c', '#2ecc71'],
                     alpha=0.8)
        ax.plot(dates, df_feat['y'], color='black', linewidth=1.5, label='Actual', zorder=5)
        ax.set_title('Sales Decomposition: Baseline + Trend + Media + Holidays',
                      fontsize=14, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('y (Sales/Revenue)')
        ax.legend(loc='upper left')
        fig.tight_layout()
        fig.savefig(output_path / 'channel_decomposition.png')
        plt.close(fig)

        # 5. Media channel contribution pie chart (average)
        media_avg = {}
        for f in media_features:
            avg_contrib = float(np.mean(np.abs(contributions[f])))
            media_avg[f] = avg_contrib

        fig, ax = plt.subplots(figsize=(8, 8))
        labels = list(media_avg.keys())
        sizes = list(media_avg.values())
        colors_pie = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
        ax.pie(sizes, labels=labels, autopct='%1.1f%%',
               colors=colors_pie[:len(labels)], startangle=90)
        ax.set_title('Average Media Channel Contribution Share', fontsize=14, fontweight='bold')
        fig.tight_layout()
        fig.savefig(output_path / 'media_contribution_share.png')
        plt.close(fig)

    # 6. Model comparison table
    results = metadata['results']
    comp_df = pd.DataFrame(results).T
    comp_cols = ['val_RMSE', 'val_R2', 'test_RMSE', 'test_R2', 'cv_RMSE_mean']
    comp_df = comp_df[comp_cols].round(4)

    fig, ax = plt.subplots(figsize=(12, 3))
    ax.axis('tight')
    ax.axis('off')
    table = ax.table(cellText=comp_df.values,
                     colLabels=comp_df.columns,
                     rowLabels=comp_df.index,
                     cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    ax.set_title('Model Comparison', fontsize=14, fontweight='bold', pad=20)
    fig.tight_layout()
    fig.savefig(output_path / 'model_comparison.png', bbox_inches='tight')
    plt.close(fig)

    print(f"✓ All evaluation plots saved to {output_dir}/")
    return metadata


if __name__ == '__main__':
    generate_evaluation_plots()
