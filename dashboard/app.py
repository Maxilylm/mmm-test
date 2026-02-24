"""
Media Mix Modeling - Interactive Dashboard

Streamlit dashboard with:
- KPI overview metrics
- Actual vs Predicted time series
- Channel contribution decomposition
- Media ROI analysis
- Budget optimization simulator
- Model performance details
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.processing import (
    build_features, MEDIA_CHANNELS, RECOMMENDED_FEATURES,
    DEFAULT_ADSTOCK_DECAY, DEFAULT_HILL_PARAMS
)

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="MMM Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# LOAD DATA & MODEL
# ============================================================
@st.cache_data
def load_data():
    df = pd.read_csv(PROJECT_ROOT / 'data/raw/data_mmm.csv')
    df_feat, feature_names = build_features(df)
    df_feat['date'] = pd.to_datetime(df_feat['date'])
    return df_feat, feature_names

@st.cache_resource
def load_model():
    model = joblib.load(PROJECT_ROOT / 'models/best_model.joblib')
    scaler = joblib.load(PROJECT_ROOT / 'models/scaler.joblib')
    with open(PROJECT_ROOT / 'models/model_metadata.json') as f:
        metadata = json.load(f)
    return model, scaler, metadata

df_feat, feature_names = load_data()
model, scaler, metadata = load_model()

# Generate predictions
from sklearn.preprocessing import StandardScaler
X_all = pd.DataFrame(
    scaler.transform(df_feat[feature_names]),
    columns=feature_names, index=df_feat.index
)
df_feat['y_pred'] = model.predict(X_all)
dates = df_feat['date']

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("📊 MMM Dashboard")
st.sidebar.markdown("---")

# Date filter
date_range = st.sidebar.date_input(
    "Date Range",
    value=(dates.min(), dates.max()),
    min_value=dates.min(),
    max_value=dates.max()
)

if len(date_range) == 2:
    mask = (dates >= pd.Timestamp(date_range[0])) & (dates <= pd.Timestamp(date_range[1]))
    df_filtered = df_feat[mask].copy()
else:
    df_filtered = df_feat.copy()

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model**: {metadata['best_model']}")
st.sidebar.markdown(f"**Features**: {len(feature_names)}")
st.sidebar.markdown(f"**Data**: {len(df_feat)} weeks")

# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Overview", "Channel Analysis", "Decomposition",
    "Budget Optimizer", "Model Performance"
])

# ============================================================
# TAB 1: OVERVIEW
# ============================================================
with tab1:
    st.header("Performance Overview")

    # KPI Row
    col1, col2, col3, col4 = st.columns(4)

    total_sales = df_filtered['y'].sum()
    avg_weekly = df_filtered['y'].mean()
    model_r2 = metadata['results'][metadata['best_model']]['test_R2']
    model_rmse = metadata['results'][metadata['best_model']]['test_RMSE']

    col1.metric("Total Sales (Period)", f"{total_sales:.1f}")
    col2.metric("Avg Weekly Sales", f"{avg_weekly:.2f}")
    col3.metric("Model R²", f"{model_r2:.3f}")
    col4.metric("Test RMSE", f"{model_rmse:.4f}")

    st.markdown("---")

    # Actual vs Predicted
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_filtered['date'], y=df_filtered['y'],
        mode='lines', name='Actual',
        line=dict(color='#2c3e50', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=df_filtered['date'], y=df_filtered['y_pred'],
        mode='lines', name='Predicted',
        line=dict(color='#e74c3c', width=2, dash='dot')
    ))

    # Mark train/val/test split
    train_end_idx = int(len(df_feat) * 0.75)
    val_end_idx = int(len(df_feat) * 0.875)

    for idx, label, dash in [(train_end_idx, "Val Start", "dash"), (val_end_idx, "Test Start", "dot")]:
        x_val = str(df_feat['date'].iloc[idx].date())
        fig.add_shape(type="line", x0=x_val, x1=x_val, y0=0, y1=1,
                      yref="paper", line=dict(dash=dash, color="gray", width=1), opacity=0.5)
        fig.add_annotation(x=x_val, y=1, yref="paper", text=label,
                           showarrow=False, font=dict(size=10, color="gray"))

    fig.update_layout(
        title='Actual vs Predicted Sales (Weekly)',
        xaxis_title='Date', yaxis_title='Sales',
        height=450, template='plotly_white',
        legend=dict(orientation='h', yanchor='bottom', y=1.02)
    )
    st.plotly_chart(fig, use_container_width=True)

    # Weekly media spend heatmap
    st.subheader("Weekly Media Spend Heatmap")
    media_data = df_filtered[['date'] + [c for c in MEDIA_CHANNELS if c in df_filtered.columns]]
    media_melted = media_data.melt(id_vars='date', var_name='Channel', value_name='Spend')

    fig_heat = px.density_heatmap(
        media_melted, x='date', y='Channel', z='Spend',
        color_continuous_scale='YlOrRd', nbinsx=50,
        title='Media Spend Intensity Over Time'
    )
    fig_heat.update_layout(height=350, template='plotly_white')
    st.plotly_chart(fig_heat, use_container_width=True)

# ============================================================
# TAB 2: CHANNEL ANALYSIS
# ============================================================
with tab2:
    st.header("Channel Analysis")

    if hasattr(model, 'coef_'):
        # Feature coefficients
        coef_df = pd.DataFrame({
            'Feature': feature_names,
            'Coefficient': model.coef_
        }).sort_values('Coefficient', ascending=True)

        col1, col2 = st.columns(2)

        with col1:
            fig_coef = px.bar(
                coef_df, x='Coefficient', y='Feature',
                orientation='h', title='Model Coefficients',
                color='Coefficient',
                color_continuous_scale=['#e74c3c', '#f7dc6f', '#2ecc71']
            )
            fig_coef.update_layout(height=550, template='plotly_white', showlegend=False)
            st.plotly_chart(fig_coef, use_container_width=True)

        with col2:
            # Media-only contributions
            media_features = [f for f in feature_names if 'sat' in f or 'interaction' in f]
            media_contribs = {}
            for f in media_features:
                idx = feature_names.index(f)
                media_contribs[f] = float(np.mean(np.abs(model.coef_[idx] * X_all[f])))

            contrib_df = pd.DataFrame({
                'Channel': list(media_contribs.keys()),
                'Avg Contribution': list(media_contribs.values())
            }).sort_values('Avg Contribution', ascending=False)

            fig_pie = px.pie(
                contrib_df, names='Channel', values='Avg Contribution',
                title='Media Channel Contribution Share',
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            fig_pie.update_layout(height=550)
            st.plotly_chart(fig_pie, use_container_width=True)

        # Channel spend vs target scatter
        st.subheader("Channel Spend vs Sales")
        selected_channel = st.selectbox(
            "Select Channel", MEDIA_CHANNELS,
            index=0
        )
        if selected_channel in df_filtered.columns:
            fig_scatter = px.scatter(
                df_filtered, x=selected_channel, y='y',
                trendline='lowess', title=f'{selected_channel} Spend vs Sales',
                color_discrete_sequence=['#3498db'],
                opacity=0.6
            )
            fig_scatter.update_layout(height=400, template='plotly_white')
            st.plotly_chart(fig_scatter, use_container_width=True)

# ============================================================
# TAB 3: DECOMPOSITION
# ============================================================
with tab3:
    st.header("Sales Decomposition")

    if hasattr(model, 'coef_'):
        media_features = [f for f in feature_names if 'sat' in f or 'interaction' in f]
        time_features = [f for f in feature_names if f in
                         ['trend', 'month_sin', 'month_cos', 'week_sin', 'week_cos',
                          'is_q4', 'is_summer']]
        holiday_features = [f for f in feature_names
                            if f not in media_features + time_features]

        # Per-category contributions
        baseline = np.full(len(df_filtered), model.intercept_)
        media_c = np.zeros(len(df_filtered))
        time_c = np.zeros(len(df_filtered))
        holiday_c = np.zeros(len(df_filtered))

        filtered_idx = df_filtered.index
        for i, feat in enumerate(feature_names):
            vals = model.coef_[i] * X_all.loc[filtered_idx, feat].values
            if feat in media_features:
                media_c += vals
            elif feat in time_features:
                time_c += vals
            else:
                holiday_c += vals

        fig_decomp = go.Figure()
        fig_decomp.add_trace(go.Scatter(
            x=df_filtered['date'], y=baseline,
            fill='tozeroy', name='Baseline',
            line=dict(width=0), fillcolor='rgba(149,165,166,0.4)'
        ))
        fig_decomp.add_trace(go.Scatter(
            x=df_filtered['date'], y=baseline + time_c,
            fill='tonexty', name='Trend/Seasonality',
            line=dict(width=0), fillcolor='rgba(52,152,219,0.4)'
        ))
        fig_decomp.add_trace(go.Scatter(
            x=df_filtered['date'], y=baseline + time_c + media_c,
            fill='tonexty', name='Media',
            line=dict(width=0), fillcolor='rgba(231,76,60,0.4)'
        ))
        fig_decomp.add_trace(go.Scatter(
            x=df_filtered['date'], y=baseline + time_c + media_c + holiday_c,
            fill='tonexty', name='Holidays/Events',
            line=dict(width=0), fillcolor='rgba(46,204,113,0.4)'
        ))
        fig_decomp.add_trace(go.Scatter(
            x=df_filtered['date'], y=df_filtered['y'],
            mode='lines', name='Actual',
            line=dict(color='black', width=2)
        ))

        fig_decomp.update_layout(
            title='Sales Decomposition: Baseline + Trend + Media + Holidays',
            xaxis_title='Date', yaxis_title='Sales',
            height=500, template='plotly_white',
            legend=dict(orientation='h', yanchor='bottom', y=1.02)
        )
        st.plotly_chart(fig_decomp, use_container_width=True)

        # Average contribution percentages
        total_pred = baseline.mean() + time_c.mean() + media_c.mean() + holiday_c.mean()
        st.subheader("Average Contribution Breakdown")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Baseline", f"{baseline.mean()/total_pred*100:.1f}%")
        col2.metric("Trend/Seasonality", f"{time_c.mean()/total_pred*100:.1f}%")
        col3.metric("Media", f"{media_c.mean()/total_pred*100:.1f}%")
        col4.metric("Holidays/Events", f"{holiday_c.mean()/total_pred*100:.1f}%")

# ============================================================
# TAB 4: BUDGET OPTIMIZER
# ============================================================
with tab4:
    st.header("Budget Optimizer (Scenario Simulator)")
    st.markdown("Adjust media spend levels to simulate impact on sales.")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Adjust Channel Spend")
        multipliers = {}
        channel_groups = {
            'Digital (FB+YT)': 'digital_total_sat',
            'Social (IG+TW)': 'social_mid_sat',
            'TikTok': 'TikTok_sat',
            'Offline (TV+Radio+OOH)': 'offline_total_sat',
        }

        for label, feat in channel_groups.items():
            multipliers[feat] = st.slider(
                f"{label} multiplier",
                min_value=0.0, max_value=3.0, value=1.0, step=0.1,
                key=f"slider_{feat}"
            )

    with col2:
        st.subheader("Simulated Impact")

        # Compute baseline and adjusted predictions
        X_sim = X_all.copy()
        for feat, mult in multipliers.items():
            if feat in X_sim.columns:
                X_sim[feat] = X_sim[feat] * mult
            # Also adjust interactions
            if feat == 'digital_total_sat' and 'tv_digital_interaction' in X_sim.columns:
                X_sim['tv_digital_interaction'] = X_sim['tv_digital_interaction'] * mult
            if feat == 'TikTok_sat' and 'fb_tiktok_interaction' in X_sim.columns:
                X_sim['fb_tiktok_interaction'] = X_sim['fb_tiktok_interaction'] * mult

        y_sim = model.predict(X_sim)
        y_baseline = df_feat['y_pred'].values

        lift = (y_sim.sum() - y_baseline.sum()) / y_baseline.sum() * 100

        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("Baseline Sales", f"{y_baseline.sum():.1f}")
        metric_col2.metric("Simulated Sales", f"{y_sim.sum():.1f}")
        metric_col3.metric("Lift", f"{lift:+.2f}%")

        fig_sim = go.Figure()
        fig_sim.add_trace(go.Scatter(
            x=df_feat['date'], y=y_baseline,
            mode='lines', name='Baseline',
            line=dict(color='#95a5a6', width=1.5)
        ))
        fig_sim.add_trace(go.Scatter(
            x=df_feat['date'], y=y_sim,
            mode='lines', name='Simulated',
            line=dict(color='#e74c3c', width=2)
        ))
        fig_sim.update_layout(
            title='Baseline vs Simulated Sales',
            height=400, template='plotly_white',
            legend=dict(orientation='h', yanchor='bottom', y=1.02)
        )
        st.plotly_chart(fig_sim, use_container_width=True)

# ============================================================
# TAB 5: MODEL PERFORMANCE
# ============================================================
with tab5:
    st.header("Model Performance Details")

    # Model comparison table
    results = metadata['results']
    comp_df = pd.DataFrame(results).T
    display_cols = ['train_RMSE', 'val_RMSE', 'test_RMSE', 'val_R2', 'test_R2',
                    'cv_RMSE_mean', 'cv_RMSE_std']
    display_cols = [c for c in display_cols if c in comp_df.columns]

    st.subheader("Model Comparison")
    styled = comp_df[display_cols].round(4).style.highlight_min(
        subset=['val_RMSE', 'test_RMSE'], color='#d5f5e3'
    ).highlight_max(
        subset=['val_R2', 'test_R2'], color='#d5f5e3'
    )
    st.dataframe(styled, use_container_width=True)

    st.markdown(f"**Selected model**: {metadata['best_model']}")

    # Residual plots
    col1, col2 = st.columns(2)

    residuals = df_feat['y'] - df_feat['y_pred']

    with col1:
        fig_resid = px.scatter(
            x=df_feat['y_pred'], y=residuals,
            labels={'x': 'Predicted', 'y': 'Residual'},
            title='Residuals vs Predicted',
            opacity=0.5
        )
        fig_resid.add_hline(y=0, line_dash='dash', line_color='red')
        fig_resid.update_layout(height=400, template='plotly_white')
        st.plotly_chart(fig_resid, use_container_width=True)

    with col2:
        fig_hist = px.histogram(
            residuals, nbins=25, title='Residual Distribution',
            labels={'value': 'Residual'},
            color_discrete_sequence=['#3498db']
        )
        fig_hist.update_layout(height=400, template='plotly_white', showlegend=False)
        st.plotly_chart(fig_hist, use_container_width=True)

    # Feature details
    st.subheader("Feature Names Used")
    st.code(', '.join(feature_names))
