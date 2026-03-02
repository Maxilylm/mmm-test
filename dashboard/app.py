"""
MMM Dashboard — Media Mix Modeling Interactive Dashboard
Built per frontend-ux-analyst_report.json specifications.
Data: Jan 2021 - Aug 2024 (192 weeks), 8 media channels.
Best model: tuned_ridge (Ridge alpha=0.1), Test R²=0.9423, MAPE=2.77%
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# PAGE CONFIG — must be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MMM Dashboard",
    page_icon=":chart_with_upward_trend:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CHANNEL COLORS — from frontend-ux-analyst color_scheme
# ---------------------------------------------------------------------------
CHANNEL_COLORS = {
    "Facebook": "#1877F2",
    "Instagram": "#E1306C",
    "TikTok": "#00C9A7",
    "Twitter": "#9B59B6",
    "Youtube": "#FF6B35",
    "TV": "#F4D03F",
    "Radio": "#85C1E9",
    "OOH": "#D4AC90",
}

SEMANTIC = {
    "positive_lift": "#27AE60",
    "negative_lift": "#C0392B",
    "neutral_baseline": "#95A5A6",
    "target_y_line": "#2C3E50",
    "predicted_y_line": "#8E44AD",
    "confidence_band": "rgba(142, 68, 173, 0.15)",
    "q3_background": "rgba(255, 107, 53, 0.08)",
    "q4_background": "rgba(39, 174, 96, 0.08)",
}

CHANNELS = list(CHANNEL_COLORS.keys())
DIGITAL_CHANNELS = ["Facebook", "Instagram", "TikTok", "Twitter", "Youtube"]
TRADITIONAL_CHANNELS = ["TV", "Radio", "OOH"]

# Holiday lift values from EDA report
HOLIDAY_LIFTS = {
    "Veterans_Day": 29.6,
    "Thanksgiving": 25.7,
    "Christmas_Day": 10.6,
    "Labor_Day": -4.1,
    "New_Year's_Day": -1.0,
    "Independence_Day": -14.5,
}

# Correlations with y from EDA report
CHANNEL_CORRELATIONS = {
    "Facebook": 0.8158,
    "Youtube": 0.805,
    "Twitter": 0.5725,
    "Instagram": 0.5467,
    "TikTok": 0.366,
    "Radio": 0.164,
    "TV": 0.0716,
    "OOH": 0.0619,
}

# Zero-spend pct from EDA
ZERO_SPEND_PCT = {
    "Facebook": 0.0,
    "Instagram": 0.0,
    "TikTok": 0.0,
    "Twitter": 0.0,
    "Youtube": 0.0,
    "TV": 65.1,
    "Radio": 70.3,
    "OOH": 67.7,
}

# Channel contribution share from channel_contributions.json (tuned_ridge)
CHANNEL_CONTRIBUTION_SHARE = {
    "facebook": 16.77,
    "instagram": 18.30,
    "tiktok": 31.32,
    "twitter": 22.86,
    "youtube": 2.62,
    "tv": 0.28,
    "radio": 1.70,
    "ooh": 6.15,
}

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_PATH = os.path.join(BASE_DIR, "data_mmm(in).csv")
X_TRAIN_PATH = os.path.join(BASE_DIR, "data", "processed", "X_train.csv")
X_TEST_PATH = os.path.join(BASE_DIR, "data", "processed", "X_test.csv")
Y_TRAIN_PATH = os.path.join(BASE_DIR, "data", "processed", "y_train.csv")
Y_TEST_PATH = os.path.join(BASE_DIR, "data", "processed", "y_test.csv")
X_TRAIN_SCALED_PATH = os.path.join(BASE_DIR, "data", "processed", "X_train_scaled.npy")
X_TEST_SCALED_PATH = os.path.join(BASE_DIR, "data", "processed", "X_test_scaled.npy")
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")
SCALER_PATH = os.path.join(BASE_DIR, "data", "processed", "scaler.joblib")
FEATURE_NAMES_PATH = os.path.join(BASE_DIR, "data", "processed", "feature_names.json")
EVAL_REPORT_PATH = os.path.join(BASE_DIR, "reports", "evaluation_report.json")
MODEL_COMPARISON_PATH = os.path.join(BASE_DIR, "reports", "model_comparison.json")
FEATURE_IMP_PATH = os.path.join(BASE_DIR, "reports", "feature_importance.json")
CHANNEL_CONTRIB_PATH = os.path.join(BASE_DIR, "reports", "channel_contributions.json")

# ---------------------------------------------------------------------------
# DATA LOADERS (cached)
# ---------------------------------------------------------------------------

@st.cache_data
def load_raw_data():
    df = pd.read_csv(DATA_RAW_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["special_event"] = ((df["event_1"] == 1) | (df["event_2"] == 1) | (df["event_3"] == 1)).astype(int)
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["total_spend"] = df[CHANNELS].sum(axis=1)
    df["digital_spend"] = df[DIGITAL_CHANNELS].sum(axis=1)
    df["traditional_spend"] = df[TRADITIONAL_CHANNELS].sum(axis=1)
    return df


@st.cache_data
def load_processed_data():
    result = {}
    if os.path.exists(X_TRAIN_PATH):
        X_train = pd.read_csv(X_TRAIN_PATH)
        if "Unnamed: 0" in X_train.columns:
            X_train = X_train.drop(columns=["Unnamed: 0"])
        result["X_train"] = X_train
    if os.path.exists(X_TEST_PATH):
        X_test = pd.read_csv(X_TEST_PATH)
        if "Unnamed: 0" in X_test.columns:
            X_test = X_test.drop(columns=["Unnamed: 0"])
        result["X_test"] = X_test
    if os.path.exists(Y_TRAIN_PATH):
        y_train = pd.read_csv(Y_TRAIN_PATH)
        result["y_train"] = y_train
    if os.path.exists(Y_TEST_PATH):
        y_test = pd.read_csv(Y_TEST_PATH)
        result["y_test"] = y_test
    if os.path.exists(X_TRAIN_SCALED_PATH):
        result["X_train_scaled"] = np.load(X_TRAIN_SCALED_PATH)
    if os.path.exists(X_TEST_SCALED_PATH):
        result["X_test_scaled"] = np.load(X_TEST_SCALED_PATH)
    if os.path.exists(FEATURE_NAMES_PATH):
        with open(FEATURE_NAMES_PATH) as f:
            result["feature_names"] = json.load(f)
    return result


@st.cache_resource
def load_model():
    try:
        import joblib
        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
            scaler = None
            if os.path.exists(SCALER_PATH):
                scaler = joblib.load(SCALER_PATH)
            return model, scaler
    except Exception:
        pass
    return None, None


@st.cache_data
def load_eval_report():
    if os.path.exists(EVAL_REPORT_PATH):
        with open(EVAL_REPORT_PATH) as f:
            return json.load(f)
    return None


@st.cache_data
def load_model_comparison():
    if os.path.exists(MODEL_COMPARISON_PATH):
        with open(MODEL_COMPARISON_PATH) as f:
            return json.load(f)
    return None


@st.cache_data
def load_feature_importance():
    if os.path.exists(FEATURE_IMP_PATH):
        with open(FEATURE_IMP_PATH) as f:
            return json.load(f)
    return None


@st.cache_data
def load_channel_contributions():
    if os.path.exists(CHANNEL_CONTRIB_PATH):
        with open(CHANNEL_CONTRIB_PATH) as f:
            return json.load(f)
    return None


# ---------------------------------------------------------------------------
# COMPUTE PREDICTIONS (cached)
# ---------------------------------------------------------------------------

@st.cache_data
def compute_predictions():
    """Compute actual vs predicted using stored scaled arrays."""
    processed = load_processed_data()
    model, scaler = load_model()
    if model is None:
        return None, None, None, None

    results = {}
    try:
        if "X_train_scaled" in processed and "y_train" in processed:
            X_tr = processed["X_train_scaled"]
            y_tr_df = processed["y_train"]
            y_pred_tr = model.predict(X_tr)
            results["train"] = {
                "dates": pd.to_datetime(y_tr_df["date"]),
                "actual": y_tr_df["y"].values,
                "predicted": y_pred_tr,
            }
        if "X_test_scaled" in processed and "y_test" in processed:
            X_te = processed["X_test_scaled"]
            y_te_df = processed["y_test"]
            y_pred_te = model.predict(X_te)
            results["test"] = {
                "dates": pd.to_datetime(y_te_df["date"]),
                "actual": y_te_df["y"].values,
                "predicted": y_pred_te,
            }
        return results
    except Exception:
        return None


# ---------------------------------------------------------------------------
# SESSION STATE INIT
# ---------------------------------------------------------------------------

def init_session_state(df):
    if "sim_channel_spends" not in st.session_state:
        avg_spend = {ch: float(df[ch].mean()) for ch in CHANNELS}
        st.session_state["sim_channel_spends"] = avg_spend.copy()
    if "sim_baseline_spends" not in st.session_state:
        avg_spend = {ch: float(df[ch].mean()) for ch in CHANNELS}
        st.session_state["sim_baseline_spends"] = avg_spend.copy()
    if "sim_last_channel" not in st.session_state:
        st.session_state["sim_last_channel"] = "Facebook"
    if "saved_scenarios" not in st.session_state:
        st.session_state["saved_scenarios"] = []
    if "spend_view" not in st.session_state:
        st.session_state["spend_view"] = "Share %"
    if "sim_scenario_name" not in st.session_state:
        st.session_state["sim_scenario_name"] = "Scenario 1"


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------

def render_sidebar(df):
    with st.sidebar:
        st.title("MMM Dashboard")
        st.caption("Media Mix Modeling — Interactive Analytics")

        with st.expander("Filters & Settings", expanded=True):
            date_min = df["date"].min().date()
            date_max = df["date"].max().date()

            date_range = st.date_input(
                "Date Range",
                value=(date_min, date_max),
                min_value=date_min,
                max_value=date_max,
                key="date_range",
            )
            if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
                start_date, end_date = date_range
            else:
                start_date, end_date = date_min, date_max

            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("Select All", key="sel_all"):
                    st.session_state["channel_select"] = CHANNELS
            with col_b:
                if st.button("Clear All", key="clear_all"):
                    st.session_state["channel_select"] = []

            selected_channels = st.multiselect(
                "Media Channels",
                options=CHANNELS,
                default=CHANNELS,
                key="channel_select",
            )

            granularity = st.radio(
                "Time Granularity",
                options=["Weekly", "Monthly", "Quarterly"],
                index=0,
                key="granularity",
            )

            show_holidays = st.toggle("Show Holiday Annotations", value=True, key="show_holidays")

        st.markdown("---")
        st.caption("Data: Jan 2021 - Aug 2024 (192 weeks)")
        st.info("Note: 2024 data covers Jan-Aug only. Q4 2024 not available.")

        # Data dictionary
        with st.expander("Data Dictionary"):
            st.markdown(
                """
**y**: Normalized revenue/conversion metric (weekly).
**Spend values**: Spend index (not raw dollars). TikTok highest avg spend (index ~1.5).
**Holiday flags**: Binary (1 = holiday week).
**special_event**: OR of event_1/event_2/event_3 (3 active weeks total).
**Data fingerprint**: sha256:2966f17347c1b682...
                """
            )

    # Filter dataframe
    mask = (df["date"].dt.date >= start_date) & (df["date"].dt.date <= end_date)
    filtered_df = df[mask].copy()
    n_total = len(df)
    n_filtered = len(filtered_df)
    st.sidebar.caption(f"Showing {n_filtered} of {n_total} weeks")

    return filtered_df, selected_channels, granularity, show_holidays


# ---------------------------------------------------------------------------
# HELPER: aggregate by granularity
# ---------------------------------------------------------------------------

def aggregate_df(df, granularity):
    if granularity == "Weekly":
        return df.copy()
    elif granularity == "Monthly":
        df2 = df.copy()
        df2["period"] = df2["date"].dt.to_period("M").dt.to_timestamp()
        agg_dict = {"y": "mean", "total_spend": "sum", "digital_spend": "sum", "traditional_spend": "sum"}
        for ch in CHANNELS:
            agg_dict[ch] = "sum"
        for hol in HOLIDAY_LIFTS.keys():
            if hol in df2.columns:
                agg_dict[hol] = "max"
        return df2.groupby("period").agg(agg_dict).reset_index().rename(columns={"period": "date"})
    else:  # Quarterly
        df2 = df.copy()
        df2["period"] = df2["date"].dt.to_period("Q").dt.to_timestamp()
        agg_dict = {"y": "mean", "total_spend": "sum", "digital_spend": "sum", "traditional_spend": "sum"}
        for ch in CHANNELS:
            agg_dict[ch] = "sum"
        for hol in HOLIDAY_LIFTS.keys():
            if hol in df2.columns:
                agg_dict[hol] = "max"
        return df2.groupby("period").agg(agg_dict).reset_index().rename(columns={"period": "date"})


# ---------------------------------------------------------------------------
# TAB 1 — OVERVIEW
# ---------------------------------------------------------------------------

def render_overview(df, filtered_df, selected_channels, granularity, show_holidays):
    st.header("Executive Overview")

    # Check if 2024 data in range
    if filtered_df["date"].dt.year.max() >= 2024:
        st.info("The selected date range includes 2024 data. Note: only Jan-Aug 2024 is available — Q4 2024 is not in the dataset.")

    # ---- ROW 1: KPI Metrics ----
    col1, col2, col3, col4 = st.columns(4)

    total_y = filtered_df["y"].sum()
    avg_weekly_y = filtered_df["y"].mean()
    total_spend = filtered_df["total_spend"].sum()
    digital_spend = filtered_df["digital_spend"].sum()
    traditional_spend = filtered_df["traditional_spend"].sum()
    digital_pct = (digital_spend / total_spend * 100) if total_spend > 0 else 0.0

    # Prior period for delta (same length, immediately before)
    n_weeks = len(filtered_df)
    prior_start_idx = filtered_df.index.min() - n_weeks
    prior_end_idx = filtered_df.index.min() - 1
    prior_df = df.iloc[max(0, prior_start_idx):max(0, prior_end_idx + 1)]

    if len(prior_df) > 0:
        prior_total_y = prior_df["y"].sum()
        prior_avg_y = prior_df["y"].mean()
        prior_total_spend = prior_df["total_spend"].sum()
        prior_digital_pct = (
            prior_df["digital_spend"].sum() / prior_df["total_spend"].sum() * 100
        ) if prior_df["total_spend"].sum() > 0 else digital_pct
        delta_total_y = total_y - prior_total_y
        delta_avg_y = avg_weekly_y - prior_avg_y
        delta_spend = total_spend - prior_total_spend
        delta_digital_pct = digital_pct - prior_digital_pct
    else:
        delta_total_y = None
        delta_avg_y = None
        delta_spend = None
        delta_digital_pct = None

    with col1:
        st.metric(
            label="Total y (Sum)",
            value=f"{total_y:,.2f}",
            delta=f"{delta_total_y:+,.2f}" if delta_total_y is not None else None,
        )
    with col2:
        st.metric(
            label="Avg Weekly y",
            value=f"{avg_weekly_y:.2f}",
            delta=f"{delta_avg_y:+.2f}" if delta_avg_y is not None else None,
        )
    with col3:
        st.metric(
            label="Total Media Spend Index",
            value=f"{total_spend:,.2f}",
            delta=f"{delta_spend:+,.2f}" if delta_spend is not None else None,
            help="Spend values are a spend index, not raw dollars.",
        )
    with col4:
        st.metric(
            label="Digital vs Traditional Split",
            value=f"{digital_pct:.1f}% Digital",
            delta=f"{delta_digital_pct:+.1f}pp vs prior period" if delta_digital_pct is not None else "74% digital in 2021",
            help="EDA baseline: ~74% digital vs 26% traditional in 2021. Traditional grew +85-94% over time.",
        )

    # ---- ROW 2: Time series with media overlay ----
    agg_df = aggregate_df(filtered_df, granularity)

    fig_ts = make_subplots(specs=[[{"secondary_y": True}]])

    # Rolling mean on weekly data
    if granularity == "Weekly" and len(agg_df) >= 12:
        rolling_mean = agg_df["y"].rolling(12, min_periods=1).mean()
        fig_ts.add_trace(
            go.Scatter(
                x=agg_df["date"], y=rolling_mean,
                name="12-wk Rolling Mean",
                line=dict(color="#95A5A6", width=1.5, dash="dot"),
                opacity=0.7,
            ),
            secondary_y=False,
        )

    fig_ts.add_trace(
        go.Scatter(
            x=agg_df["date"], y=agg_df["y"],
            name="y (target)",
            line=dict(color=SEMANTIC["target_y_line"], width=2.5),
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>y = %{y:.3f}<extra></extra>",
        ),
        secondary_y=False,
    )

    # Stacked area for selected channels (normalized 0-1)
    channels_to_show = [ch for ch in selected_channels if ch in agg_df.columns]
    if channels_to_show:
        spend_data = agg_df[channels_to_show]
        spend_max = spend_data.values.max()
        if spend_max > 0:
            for i, ch in enumerate(channels_to_show):
                norm_spend = agg_df[ch] / spend_max
                fig_ts.add_trace(
                    go.Scatter(
                        x=agg_df["date"], y=norm_spend,
                        name=f"{ch} (spend norm.)",
                        stackgroup="spend",
                        line=dict(width=0),
                        fillcolor=CHANNEL_COLORS[ch] + "55",
                        opacity=0.6,
                        hovertemplate=f"<b>{ch}</b><br>Spend index: %{{customdata:.3f}}<extra></extra>",
                        customdata=agg_df[ch],
                    ),
                    secondary_y=True,
                )

    # Holiday annotations
    if show_holidays:
        holiday_col_map = {
            "Veterans_Day": ("Veterans Day +29.6%", SEMANTIC["positive_lift"]),
            "Thanksgiving": ("Thanksgiving +25.7%", SEMANTIC["positive_lift"]),
            "Christmas_Day": ("Christmas +10.6%", SEMANTIC["positive_lift"]),
            "Labor_Day": ("Labor Day -4.1%", SEMANTIC["negative_lift"]),
            "Independence_Day": ("July 4th -14.5%", SEMANTIC["negative_lift"]),
            "New_Year's_Day": ("New Year -1.0%", SEMANTIC["negative_lift"]),
        }
        for hol_col, (label, color) in holiday_col_map.items():
            if hol_col in filtered_df.columns:
                hol_dates = filtered_df[filtered_df[hol_col] == 1]["date"]
                for hol_date in hol_dates:
                    fig_ts.add_vline(
                        x=hol_date.timestamp() * 1000,
                        line_dash="dash",
                        line_color=color,
                        line_width=1,
                        annotation_text=label,
                        annotation_position="top",
                        annotation_font_size=9,
                    )

    fig_ts.update_layout(
        title=f"Target y with Media Spend Overlay ({granularity})",
        height=420,
        xaxis=dict(title="Date", rangeslider=dict(visible=True)),
        yaxis=dict(title="y (target)", side="left"),
        yaxis2=dict(title="Normalized Spend (stacked)", side="right", showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                buttons=[
                    dict(label="1Y", method="relayout", args=[{"xaxis.range": [agg_df["date"].max() - pd.DateOffset(years=1), agg_df["date"].max()]}]),
                    dict(label="2Y", method="relayout", args=[{"xaxis.range": [agg_df["date"].max() - pd.DateOffset(years=2), agg_df["date"].max()]}]),
                    dict(label="All", method="relayout", args=[{"xaxis.autorange": True}]),
                ],
                pad={"r": 10, "t": 10},
                showactive=True,
                x=0.0, xanchor="left", y=1.15, yanchor="top",
            )
        ],
    )
    st.plotly_chart(fig_ts, use_container_width=True)

    # ---- ROW 3: Heatmap + Holiday lift ----
    col_heat, col_holiday = st.columns([1.2, 0.8])

    with col_heat:
        # Month x Year heatmap using full filtered data (weekly mean by month-year)
        heat_df = filtered_df.copy()
        heat_df["month_name"] = heat_df["date"].dt.strftime("%b")
        heat_df["year_str"] = heat_df["date"].dt.year.astype(str)
        pivot = heat_df.groupby(["year_str", "month"])["y"].mean().reset_index()
        pivot = pivot.pivot(index="year_str", columns="month", values="y")
        # Ensure columns are ordered 1-12
        all_months = list(range(1, 13))
        pivot = pivot.reindex(columns=all_months)
        month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        year_labels = sorted(pivot.index.tolist())
        pivot = pivot.reindex(year_labels)

        fig_heat = go.Figure(go.Heatmap(
            z=pivot.values,
            x=month_labels,
            y=year_labels,
            colorscale="RdYlGn",
            hovertemplate="<b>%{y} %{x}</b><br>Avg y = %{z:.2f}<extra></extra>",
            colorbar=dict(title="Avg y"),
        ))
        fig_heat.update_layout(
            title="Monthly Avg y by Year (Q3 Trough, Q4 Peak)",
            height=350,
            xaxis_title="Month",
            yaxis_title="Year",
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    with col_holiday:
        holiday_display = {
            "Veterans Day": HOLIDAY_LIFTS["Veterans_Day"],
            "Thanksgiving": HOLIDAY_LIFTS["Thanksgiving"],
            "Christmas": HOLIDAY_LIFTS["Christmas_Day"],
            "Labor Day": HOLIDAY_LIFTS["Labor_Day"],
            "New Year's Day": HOLIDAY_LIFTS["New_Year's_Day"],
            "Independence Day": HOLIDAY_LIFTS["Independence_Day"],
        }
        hol_names = list(holiday_display.keys())
        hol_values = list(holiday_display.values())
        hol_colors = [SEMANTIC["positive_lift"] if v >= 0 else SEMANTIC["negative_lift"] for v in hol_values]

        # Sort by value descending
        sorted_pairs = sorted(zip(hol_values, hol_names, hol_colors), reverse=True)
        hol_values_s, hol_names_s, hol_colors_s = zip(*sorted_pairs)

        fig_hol = go.Figure(go.Bar(
            x=list(hol_values_s),
            y=list(hol_names_s),
            orientation="h",
            marker_color=list(hol_colors_s),
            text=[f"{v:+.1f}%" for v in hol_values_s],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Lift = %{x:+.1f}%<extra></extra>",
        ))
        fig_hol.add_vline(x=0, line_color="#333333", line_width=1.5)
        fig_hol.update_layout(
            title="Holiday Lift Effects on y (%)",
            height=350,
            xaxis_title="Lift (%)",
            yaxis_title="",
            margin=dict(l=10, r=40),
        )
        st.plotly_chart(fig_hol, use_container_width=True)


# ---------------------------------------------------------------------------
# TAB 2 — MEDIA ANALYSIS
# ---------------------------------------------------------------------------

def render_media_analysis(df, filtered_df, selected_channels, granularity):
    st.header("Media Channel Analysis")

    # ---- ROW 1: Correlation + Spend Allocation ----
    col_corr, col_alloc = st.columns(2)

    with col_corr:
        # Correlation bar chart — use live data if possible, else from EDA
        corr_channels = []
        corr_values = []
        for ch in CHANNELS:
            if ch in filtered_df.columns and len(filtered_df) > 5:
                r = filtered_df[ch].corr(filtered_df["y"])
            else:
                r = CHANNEL_CORRELATIONS[ch]
            corr_channels.append(ch)
            corr_values.append(round(r, 4))

        # Sort by correlation descending
        sorted_pairs = sorted(zip(corr_values, corr_channels), reverse=True)
        corr_values_s, corr_channels_s = zip(*sorted_pairs)
        bar_colors = [CHANNEL_COLORS[ch] for ch in corr_channels_s]
        opacities = [0.4 + 0.6 * abs(v) for v in corr_values_s]

        fig_corr = go.Figure(go.Bar(
            x=list(corr_values_s),
            y=list(corr_channels_s),
            orientation="h",
            marker=dict(
                color=[CHANNEL_COLORS[ch] for ch in corr_channels_s],
                opacity=opacities,
            ),
            text=[f"r = {v:.3f}" for v in corr_values_s],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Pearson r with y = %{x:.3f}<extra></extra>",
        ))
        fig_corr.add_vline(x=0.5, line_dash="dash", line_color="#666666",
                           annotation_text="Strong (r=0.5)", annotation_position="top")
        fig_corr.update_layout(
            title="Channel Correlation with Target y",
            height=350,
            xaxis_title="Pearson r",
            xaxis=dict(range=[-0.1, 1.0]),
            yaxis_title="",
        )
        st.plotly_chart(fig_corr, use_container_width=True)
        st.warning("Facebook and Youtube are highly correlated (r=0.97). Model attribution between these channels carries high uncertainty. Consider interpreting them as a combined digital video budget.")

    with col_alloc:
        spend_view = st.radio(
            "Spend View",
            options=["Share %", "Absolute Spend"],
            horizontal=True,
            key="spend_view_radio",
        )
        if spend_view == "Share %":
            spend_sums = {ch: filtered_df[ch].sum() for ch in CHANNELS}
            total_sp = sum(spend_sums.values())
            labels = list(spend_sums.keys())
            values = [v / total_sp * 100 if total_sp > 0 else 0 for v in spend_sums.values()]
            colors = [CHANNEL_COLORS[ch] for ch in labels]

            fig_donut = go.Figure(go.Pie(
                labels=labels,
                values=values,
                hole=0.5,
                marker=dict(colors=colors),
                textinfo="label+percent",
                hovertemplate="<b>%{label}</b><br>Share: %{percent}<br>Spend index: %{value:.1f}%<extra></extra>",
            ))
            fig_donut.update_layout(
                title="Spend Share by Channel",
                height=350,
                annotations=[dict(text="Spend<br>Share", x=0.5, y=0.5, font_size=14, showarrow=False)],
            )
            st.plotly_chart(fig_donut, use_container_width=True)
        else:
            # Grouped bar: avg spend by channel per year
            yr_ch_data = []
            for yr in sorted(filtered_df["year"].unique()):
                yr_df = filtered_df[filtered_df["year"] == yr]
                for ch in CHANNELS:
                    yr_ch_data.append({"Year": str(yr), "Channel": ch, "Avg Spend": yr_df[ch].mean()})
            yr_ch_df = pd.DataFrame(yr_ch_data)

            fig_yr = px.bar(
                yr_ch_df, x="Year", y="Avg Spend", color="Channel",
                barmode="group",
                color_discrete_map=CHANNEL_COLORS,
                title="Average Spend by Channel and Year",
                height=350,
            )
            st.plotly_chart(fig_yr, use_container_width=True)
        st.info("TikTok has the highest average spend share (~23.6%) despite lower y correlation (r=0.37). Facebook/Youtube declined 25-17% while TV/Radio/OOH grew +85-94%.")

    # ---- ROW 2: Stacked bar — avg spend by channel and year ----
    st.subheader("Budget Shift by Year (Digital vs Traditional)")
    st.caption("Traditional media spend tripled from 2021 to 2024 while digital channels contracted.")

    yr_spend = []
    for yr in sorted(filtered_df["year"].unique()):
        yr_df = filtered_df[filtered_df["year"] == yr]
        for ch in CHANNELS:
            yr_spend.append({"Year": str(yr), "Channel": ch, "Avg Weekly Spend": yr_df[ch].mean()})
    yr_spend_df = pd.DataFrame(yr_spend)

    fig_stack = px.bar(
        yr_spend_df, x="Year", y="Avg Weekly Spend", color="Channel",
        barmode="stack",
        color_discrete_map=CHANNEL_COLORS,
        title="Average Weekly Spend by Channel and Year",
        height=380,
    )
    st.plotly_chart(fig_stack, use_container_width=True)

    # ---- ROW 3: Response curves — 2 rows of 4 mini-panels ----
    st.subheader("Response Curves (Spend vs y per Channel)")
    st.info("TV, Radio, and OOH show 65-70% zero-spend weeks (flighting strategy). Flat response curves for these channels may reflect delayed carryover effects not captured in raw weekly data.")

    row_top = st.columns(4)
    row_bot = st.columns(4)
    panel_cols = row_top + row_bot

    for i, ch in enumerate(CHANNELS):
        with panel_cols[i]:
            ch_df = filtered_df[[ch, "y"]].dropna()
            ch_df = ch_df[ch_df[ch] >= 0]  # remove negatives per EDA note
            if len(ch_df) < 5:
                st.caption(f"{ch}: insufficient data")
                continue

            # OLS trend line
            x_vals = ch_df[ch].values
            y_vals = ch_df["y"].values
            try:
                coeffs = np.polyfit(x_vals, y_vals, 1)
                x_line = np.linspace(x_vals.min(), x_vals.max(), 50)
                y_line = np.polyval(coeffs, x_line)
            except Exception:
                x_line = None
                y_line = None

            fig_rc = go.Figure()
            fig_rc.add_trace(go.Scatter(
                x=x_vals, y=y_vals,
                mode="markers",
                marker=dict(color=CHANNEL_COLORS[ch], size=5, opacity=0.6),
                name=ch,
                hovertemplate=f"<b>{ch}</b><br>Spend: %{{x:.3f}}<br>y: %{{y:.3f}}<extra></extra>",
            ))
            if x_line is not None:
                fig_rc.add_trace(go.Scatter(
                    x=x_line, y=y_line,
                    mode="lines",
                    line=dict(color=CHANNEL_COLORS[ch], width=2),
                    name="OLS fit",
                    showlegend=False,
                ))
            r_val = CHANNEL_CORRELATIONS.get(ch, 0.0)
            fig_rc.update_layout(
                title=dict(text=f"{ch} (r={r_val:.2f})", font=dict(size=12)),
                height=220,
                margin=dict(l=10, r=10, t=35, b=30),
                showlegend=False,
                xaxis_title="Spend",
                yaxis_title="y",
            )
            st.plotly_chart(fig_rc, use_container_width=True)

    # ---- ROW 4: Lagged correlations + Zero spend weeks ----
    st.subheader("Adstock & Flighting Analysis")
    col_lag, col_zero = st.columns(2)

    with col_lag:
        # Compute lagged correlations 1-8 weeks
        max_lag = 8
        lag_data = []
        for lag in range(1, max_lag + 1):
            for ch in selected_channels:
                if ch in filtered_df.columns:
                    shifted = filtered_df[ch].shift(lag)
                    valid = filtered_df["y"].notna() & shifted.notna()
                    if valid.sum() > 10:
                        r = filtered_df.loc[valid, "y"].corr(shifted[valid])
                    else:
                        r = np.nan
                    lag_data.append({"Lag (weeks)": lag, "Channel": ch, "r": r})
        if lag_data:
            lag_df = pd.DataFrame(lag_data)
            fig_lag = px.line(
                lag_df, x="Lag (weeks)", y="r", color="Channel",
                color_discrete_map=CHANNEL_COLORS,
                title="Lagged Correlation with y (1-8 week lags)",
                height=350,
                markers=True,
            )
            fig_lag.add_hline(y=0, line_color="#333", line_width=1)
            fig_lag.update_layout(yaxis_title="Pearson r with y")
            st.plotly_chart(fig_lag, use_container_width=True)

    with col_zero:
        # Zero spend weeks per channel (from EDA)
        zero_channels = list(ZERO_SPEND_PCT.keys())
        zero_vals = list(ZERO_SPEND_PCT.values())
        # Also compute from filtered data
        computed_zero = {}
        for ch in CHANNELS:
            if ch in filtered_df.columns:
                n_zero = (filtered_df[ch] <= 0).sum()
                computed_zero[ch] = round(n_zero / len(filtered_df) * 100, 1) if len(filtered_df) > 0 else 0.0
            else:
                computed_zero[ch] = ZERO_SPEND_PCT.get(ch, 0.0)

        zero_vals_live = [computed_zero[ch] for ch in CHANNELS]
        fig_zero = go.Figure(go.Bar(
            x=zero_vals_live,
            y=CHANNELS,
            orientation="h",
            marker_color="#95A5A6",
            text=[f"{v:.1f}%" for v in zero_vals_live],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Zero-spend weeks: %{x:.1f}%<extra></extra>",
        ))
        fig_zero.update_layout(
            title="Zero-Spend Weeks per Channel (%)",
            height=350,
            xaxis_title="% of weeks with zero spend",
            xaxis=dict(range=[0, 85]),
        )
        st.plotly_chart(fig_zero, use_container_width=True)
        st.caption("TV/Radio/OOH use a flighting (pulsed) media strategy — flat response curves do not imply zero effectiveness. Adstock models capture delayed carryover effects not visible in raw weekly data.")


# ---------------------------------------------------------------------------
# TAB 3 — MODEL RESULTS
# ---------------------------------------------------------------------------

def render_model_results(df):
    st.header("Model Results — Tuned Ridge Regression")

    eval_report = load_eval_report()
    model_comparison = load_model_comparison()
    feat_imp_data = load_feature_importance()
    predictions = compute_predictions()

    # ---- ROW 1: KPI metrics ----
    st.subheader("Model Performance")
    col1, col2, col3, col4 = st.columns(4)

    # Best model metrics from eval_report
    if eval_report:
        train_r2 = eval_report["metrics"]["train"]["r2"]
        test_r2 = eval_report["metrics"]["test"]["r2"]
        test_rmse = eval_report["metrics"]["test"]["rmse"]
        test_mape = eval_report["metrics"]["test"]["mape"]
        train_r2_str = f"{train_r2:.4f}"
        test_r2_str = f"{test_r2:.4f}"
        test_rmse_str = f"{test_rmse:.4f}"
        test_mape_str = f"{test_mape:.2f}%"
        # Baseline naive (mean predictor) R²=0, RMSE=std(y_test)
        baseline_r2 = 0.0
        delta_r2 = test_r2 - baseline_r2
        delta_mape = None  # no baseline MAPE
    else:
        train_r2_str = "0.9929"
        test_r2_str = "0.9423"
        test_rmse_str = "0.4447"
        test_mape_str = "2.77%"
        train_r2 = 0.9929
        test_r2 = 0.9423
        test_rmse = 0.4447
        test_mape = 2.77
        delta_r2 = test_r2 - 0.0

    with col1:
        st.metric("Train R²", train_r2_str, delta=f"{train_r2 - 0.0:+.4f} vs naive")
    with col2:
        st.metric("Test R²", test_r2_str, delta=f"{delta_r2:+.4f} vs naive")
    with col3:
        st.metric("Test RMSE", test_rmse_str)
    with col4:
        st.metric("Test MAPE", test_mape_str)

    # Model comparison table
    if model_comparison:
        st.subheader("Model Comparison")
        comp_rows = []
        for m_info in model_comparison["models"]:
            comp_rows.append({
                "Model": m_info["model"],
                "Train R²": f"{m_info['train']['r2']:.4f}",
                "Test R²": f"{m_info['test']['r2']:.4f}",
                "Test RMSE": f"{m_info['test']['rmse']:.4f}",
                "Test MAPE": f"{m_info['test']['mape']:.2f}%",
                "CV RMSE": f"{m_info['cv_mean_rmse']:.4f}",
                "Best": "YES" if m_info["is_best"] else "",
            })
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # ---- ROW 2: Actual vs Predicted ----
    st.subheader("Actual vs Predicted")
    if predictions:
        all_dates, all_actual, all_pred = [], [], []
        split_date = None

        if "train" in predictions:
            all_dates.extend(predictions["train"]["dates"].tolist())
            all_actual.extend(predictions["train"]["actual"].tolist())
            all_pred.extend(predictions["train"]["predicted"].tolist())
            split_date = predictions["train"]["dates"].max()

        if "test" in predictions:
            all_dates.extend(predictions["test"]["dates"].tolist())
            all_actual.extend(predictions["test"]["actual"].tolist())
            all_pred.extend(predictions["test"]["predicted"].tolist())

        all_dates = pd.to_datetime(all_dates)
        all_actual = np.array(all_actual)
        all_pred = np.array(all_pred)
        residuals = all_actual - all_pred

        fig_avp = go.Figure()

        # Confidence band using residual std
        if eval_report:
            res_std = eval_report["diagnostics"]["residual_std"]
        else:
            res_std = float(np.std(residuals)) if len(residuals) > 0 else 0.25

        fig_avp.add_trace(go.Scatter(
            x=all_dates, y=all_pred + 1.96 * res_std,
            mode="lines", line=dict(width=0),
            name="Upper CI", showlegend=False,
        ))
        fig_avp.add_trace(go.Scatter(
            x=all_dates, y=all_pred - 1.96 * res_std,
            mode="lines", line=dict(width=0),
            fill="tonexty",
            fillcolor=SEMANTIC["confidence_band"],
            name="95% CI",
        ))
        fig_avp.add_trace(go.Scatter(
            x=all_dates, y=all_actual,
            mode="lines",
            line=dict(color=SEMANTIC["target_y_line"], width=2),
            name="Actual y",
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Actual: %{y:.3f}<extra></extra>",
        ))
        fig_avp.add_trace(go.Scatter(
            x=all_dates, y=all_pred,
            mode="lines",
            line=dict(color=SEMANTIC["predicted_y_line"], width=2, dash="dash"),
            name="Predicted y",
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Predicted: %{y:.3f}<extra></extra>",
        ))

        if split_date is not None:
            fig_avp.add_vline(
                x=split_date.timestamp() * 1000,
                line_dash="dot", line_color="#888888",
                annotation_text="Train / Test Split",
                annotation_position="top left",
            )

        fig_avp.update_layout(
            title="Actual vs Predicted y (Tuned Ridge)",
            height=400,
            xaxis_title="Date",
            yaxis_title="y",
            hovermode="x unified",
        )
        st.plotly_chart(fig_avp, use_container_width=True)
    else:
        st.info("Model predictions not available. Ensure model files are present in models/ and data/processed/.")

    # ---- ROW 3: Feature importance + Residuals ----
    col_fi, col_res = st.columns(2)

    with col_fi:
        st.subheader("Feature Importance (Top 20)")
        if feat_imp_data and "tuned_ridge" in feat_imp_data.get("models", {}):
            fi_list = feat_imp_data["models"]["tuned_ridge"][:20]
            fi_df = pd.DataFrame(fi_list)

            def feature_color(feat_name):
                for ch in CHANNELS:
                    if ch.lower() in feat_name.lower():
                        return CHANNEL_COLORS[ch]
                return SEMANTIC["neutral_baseline"]

            fi_colors = [feature_color(row["feature"]) for _, row in fi_df.iterrows()]

            fig_fi = go.Figure(go.Bar(
                x=fi_df["importance"],
                y=fi_df["feature"],
                orientation="h",
                marker_color=fi_colors,
                text=[f"{v:.3f}" for v in fi_df["importance"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Coeff: %{x:.4f}<extra></extra>",
            ))
            fig_fi.add_vline(x=0, line_color="#333", line_width=1)
            fig_fi.update_layout(
                title="Feature Importance — Ridge Coefficients (Top 20)",
                height=500,
                xaxis_title="Coefficient",
                yaxis=dict(autorange="reversed"),
                margin=dict(l=150),
            )
            st.plotly_chart(fig_fi, use_container_width=True)
        else:
            st.info("Feature importance data not available.")

    with col_res:
        st.subheader("Residuals Over Time")
        if predictions:
            if eval_report:
                res_threshold = st.slider(
                    "Residual color threshold (std devs)",
                    min_value=0.5, max_value=3.0, value=1.0, step=0.1,
                    key="res_threshold",
                )
                res_std_val = eval_report["diagnostics"]["residual_std"]
            else:
                res_threshold = 1.0
                res_std_val = float(np.std(residuals)) if len(residuals) > 0 else 0.25

            threshold_val = res_threshold * res_std_val
            res_colors = [
                SEMANTIC["negative_lift"] if abs(r) > threshold_val else "#4A90D9"
                for r in residuals
            ]

            fig_res = go.Figure()

            # Q3 background shading
            for yr in range(2021, 2025):
                fig_res.add_shape(
                    type="rect",
                    x0=pd.Timestamp(f"{yr}-07-01").timestamp() * 1000,
                    x1=pd.Timestamp(f"{yr}-09-30").timestamp() * 1000,
                    y0=-3, y1=3,
                    fillcolor=SEMANTIC["q3_background"],
                    line_width=0,
                    layer="below",
                )
                if yr < 2024:
                    fig_res.add_shape(
                        type="rect",
                        x0=pd.Timestamp(f"{yr}-10-01").timestamp() * 1000,
                        x1=pd.Timestamp(f"{yr}-12-31").timestamp() * 1000,
                        y0=-3, y1=3,
                        fillcolor=SEMANTIC["q4_background"],
                        line_width=0,
                        layer="below",
                    )

            fig_res.add_trace(go.Scatter(
                x=all_dates, y=residuals,
                mode="markers",
                marker=dict(color=res_colors, size=5),
                hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Residual: %{y:.3f}<extra></extra>",
                name="Residual",
            ))
            fig_res.add_hline(y=0, line_color="#333", line_width=1.5)

            if eval_report:
                fig_res.add_hline(y=res_std_val, line_dash="dash", line_color="#888", annotation_text="+1 SD")
                fig_res.add_hline(y=-res_std_val, line_dash="dash", line_color="#888", annotation_text="-1 SD")

            dw = eval_report["diagnostics"]["durbin_watson"] if eval_report else 1.19
            fig_res.update_layout(
                title=f"Residuals Over Time (DW={dw:.3f} — positive autocorrelation)",
                height=500,
                xaxis_title="Date",
                yaxis_title="Residual (Actual - Predicted)",
                annotations=[
                    dict(x=0.01, y=0.97, xref="paper", yref="paper",
                         text="Orange = Q3 (summer trough) | Green = Q4 (holiday peak)",
                         showarrow=False, font=dict(size=10))
                ],
            )
            st.plotly_chart(fig_res, use_container_width=True)
        else:
            st.info("Residual analysis requires model predictions.")

    # ---- ROW 4: Channel contribution decomposition ----
    st.subheader("Channel Attribution Decomposition (Stacked Area)")
    contrib_data = load_channel_contributions()
    if contrib_data and "tuned_ridge" in contrib_data.get("models", {}):
        tr_model = contrib_data["models"]["tuned_ridge"]
        y_train_df = pd.read_csv(Y_TRAIN_PATH) if os.path.exists(Y_TRAIN_PATH) else None
        y_test_df = pd.read_csv(Y_TEST_PATH) if os.path.exists(Y_TEST_PATH) else None

        if y_train_df is not None and y_test_df is not None:
            all_dates_contrib = pd.to_datetime(
                list(pd.to_datetime(y_train_df["date"])) + list(pd.to_datetime(y_test_df["date"]))
            )
            baseline = tr_model["baseline_intercept"]
            contrib_channels = list(tr_model["contributions_train"].keys())

            fig_decomp = go.Figure()

            # Base layer
            base_vals = [baseline] * len(all_dates_contrib)
            fig_decomp.add_trace(go.Scatter(
                x=all_dates_contrib, y=base_vals,
                stackgroup="one",
                name="Base (Intercept)",
                line=dict(width=0),
                fillcolor="#D5DBDB",
                hovertemplate="Base: %{y:.3f}<extra></extra>",
            ))

            for ch_key in contrib_channels:
                display_ch = ch_key.capitalize()
                ch_color = CHANNEL_COLORS.get(display_ch, SEMANTIC["neutral_baseline"])
                train_contrib = tr_model["contributions_train"].get(ch_key, [])
                test_contrib = tr_model["contributions_test"].get(ch_key, [])
                contrib_vals = list(train_contrib) + list(test_contrib)
                if len(contrib_vals) == len(all_dates_contrib):
                    fig_decomp.add_trace(go.Scatter(
                        x=all_dates_contrib, y=contrib_vals,
                        stackgroup="one",
                        name=display_ch,
                        line=dict(width=0),
                        fillcolor=ch_color + "BB",
                        hovertemplate=f"<b>{display_ch}</b>: %{{y:.3f}}<extra></extra>",
                    ))

            split_ts = pd.Timestamp("2023-10-07")
            fig_decomp.add_vline(
                x=split_ts.timestamp() * 1000,
                line_dash="dot", line_color="#666",
                annotation_text="Train / Test Split",
            )
            fig_decomp.update_layout(
                title="Channel Contribution Decomposition — Tuned Ridge (Stacked Area)",
                height=450,
                xaxis_title="Date",
                yaxis_title="y contribution",
                hovermode="x unified",
            )
            st.plotly_chart(fig_decomp, use_container_width=True)

            st.caption("Confounding disclosure: special_event coefficient estimated from n=3 observations; event_2 (2022-11-12) coincides with Veterans Day — effects cannot be separated.")
        else:
            st.info("Processed y data not found for decomposition chart.")
    else:
        st.info("Channel contribution data not available.")

    # Diagnostics info
    if eval_report:
        with st.expander("Model Diagnostics"):
            dw = eval_report["diagnostics"]["durbin_watson"]
            sw_p = eval_report["diagnostics"]["shapiro_wilk"]["p_value"]
            res_mean = eval_report["diagnostics"]["residual_mean"]
            res_std_d = eval_report["diagnostics"]["residual_std"]
            res_max = eval_report["diagnostics"]["residual_max_abs"]
            st.markdown(f"""
| Diagnostic | Value | Interpretation |
|---|---|---|
| Durbin-Watson | {dw:.4f} | Positive residual autocorrelation (DW <= 1.5) |
| Shapiro-Wilk p | {sw_p:.4f} | Non-normal residuals (p<0.05) |
| Residual Mean | {res_mean:.4f} | Near-zero (low systematic bias) |
| Residual Std | {res_std_d:.4f} | — |
| Max Abs Residual | {res_max:.4f} | Largest prediction error |
            """)
            st.markdown("**MAPE by Quarter:**")
            if "mape_by_quarter" in eval_report:
                mape_q = eval_report["mape_by_quarter"]
                q_df = pd.DataFrame(
                    [(q, v) for q, v in mape_q.items()],
                    columns=["Quarter", "MAPE (%)"]
                )
                q_df["MAPE (%)"] = q_df["MAPE (%)"].round(2)
                st.dataframe(q_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# TAB 4 — BUDGET SIMULATOR
# ---------------------------------------------------------------------------

def render_budget_simulator(df):
    st.header("Budget Simulator")
    st.caption("Adjust channel spend levels to simulate predicted y changes. Uses Tuned Ridge model.")

    model, scaler = load_model()
    processed = load_processed_data()

    if model is None:
        st.error("Model not found. Ensure models/best_model.joblib exists.")
        return

    feature_names = processed.get("feature_names", None)
    if feature_names is None:
        if os.path.exists(FEATURE_NAMES_PATH):
            with open(FEATURE_NAMES_PATH) as f:
                feature_names = json.load(f)
        else:
            st.error("Feature names not found. Cannot run budget simulator.")
            return

    # Channel mean spends from raw data
    avg_spends = {ch: float(df[ch].mean()) for ch in CHANNELS}
    max_spends = {ch: float(df[ch].max()) * 2.0 for ch in CHANNELS}

    # Initialize session state
    if "sim_channel_spends" not in st.session_state:
        st.session_state["sim_channel_spends"] = avg_spends.copy()
    if "sim_baseline_spends" not in st.session_state:
        st.session_state["sim_baseline_spends"] = avg_spends.copy()
    if "sim_last_channel" not in st.session_state:
        st.session_state["sim_last_channel"] = "Facebook"
    if "saved_scenarios" not in st.session_state:
        st.session_state["saved_scenarios"] = []

    # ---- ROW 1: Scenario context bar ----
    sc_col1, sc_col2, sc_col3 = st.columns([2, 1, 1])
    with sc_col1:
        scenario_name = st.text_input("Scenario Name", value=st.session_state.get("sim_scenario_name", "Scenario 1"), key="sim_scenario_name_input")
    with sc_col2:
        current_total = sum(st.session_state["sim_channel_spends"].values())
        baseline_total = sum(st.session_state["sim_baseline_spends"].values())
        budget_remaining = baseline_total - current_total
        st.metric("Budget vs Baseline", f"{current_total:.2f}", delta=f"{budget_remaining:+.2f} vs baseline")
    with sc_col3:
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button("Reset to Baseline"):
                st.session_state["sim_channel_spends"] = avg_spends.copy()
                st.rerun()
        with btn_col2:
            if st.button("Save Scenario"):
                if len(st.session_state["saved_scenarios"]) >= 5:
                    st.warning("Maximum 5 scenarios saved. Remove one before saving.")
                else:
                    st.session_state["saved_scenarios"].append({
                        "name": scenario_name,
                        "spends": st.session_state["sim_channel_spends"].copy(),
                    })
                    st.success(f"Scenario saved: {scenario_name}")

    # ---- ROW 2: Sliders + Predicted Output ----
    slider_col, output_col = st.columns([1, 1])

    with slider_col:
        st.subheader("Channel Spend Sliders")

        with st.expander("Digital Channels", expanded=True):
            for ch in DIGITAL_CHANNELS:
                current_val = st.session_state["sim_channel_spends"].get(ch, avg_spends[ch])
                pct_of_total = current_val / current_total * 100 if current_total > 0 else 0
                new_val = st.slider(
                    f"{ch} — {pct_of_total:.1f}% of total",
                    min_value=0.0,
                    max_value=float(max_spends[ch]),
                    value=float(current_val),
                    step=0.05,
                    key=f"sim_slider_{ch}",
                )
                if abs(new_val - current_val) > 1e-6:
                    st.session_state["sim_channel_spends"][ch] = new_val
                    st.session_state["sim_last_channel"] = ch

            st.warning("Facebook and Youtube are highly correlated (r=0.97). Changing one may reflect a proportional change in the other in model outputs.")

        with st.expander("Traditional Channels", expanded=True):
            for ch in TRADITIONAL_CHANNELS:
                current_val = st.session_state["sim_channel_spends"].get(ch, avg_spends[ch])
                pct_of_total = current_val / current_total * 100 if current_total > 0 else 0
                new_val = st.slider(
                    f"{ch} — {pct_of_total:.1f}% of total",
                    min_value=0.0,
                    max_value=float(max_spends[ch]),
                    value=float(current_val),
                    step=0.05,
                    key=f"sim_slider_{ch}",
                )
                if abs(new_val - current_val) > 1e-6:
                    st.session_state["sim_channel_spends"][ch] = new_val
                    st.session_state["sim_last_channel"] = ch

        # Budget progress bar
        budget_pct = (current_total / baseline_total * 100) if baseline_total > 0 else 100
        bar_color = "normal" if budget_pct <= 90 else ("off" if budget_pct <= 100 else "off")
        st.progress(min(int(budget_pct), 100), text=f"Budget used: {budget_pct:.1f}% of baseline")

    with output_col:
        st.subheader("Predicted Output")

        # Build a feature vector using mean values of non-channel features
        # Use X_test as reference row for non-spend features, then override channel-related features
        sim_spends = st.session_state["sim_channel_spends"]
        adstock_decay = {"Facebook": 0.4, "Instagram": 0.4, "TikTok": 0.3, "Twitter": 0.3,
                         "Youtube": 0.5, "TV": 0.7, "Radio": 0.5, "OOH": 0.5}
        hill_alpha = 2.0
        hill_gamma = 0.5

        try:
            # Use mean feature vector as base
            if "X_train" in processed:
                base_features = processed["X_train"].mean(axis=0).to_dict()
            else:
                base_features = {fn: 0.0 for fn in feature_names}

            # Override channel-specific features
            for ch in CHANNELS:
                ch_lower = ch.lower()
                spend = max(0.0, sim_spends.get(ch, avg_spends[ch]))

                # Adstock (simplified: just use spend * (1 + decay))
                decay = adstock_decay.get(ch, 0.4)
                adstock_val = spend * (1 + decay)
                if f"adstock_{ch_lower}" in base_features:
                    base_features[f"adstock_{ch_lower}"] = adstock_val

                # Hill saturation
                if adstock_val > 0:
                    hill_val = (adstock_val ** hill_alpha) / (adstock_val ** hill_alpha + hill_gamma ** hill_alpha)
                else:
                    hill_val = 0.0
                if f"sat_hill_{ch_lower}" in base_features:
                    base_features[f"sat_hill_{ch_lower}"] = hill_val

                # Rolling and lag features (use adstock_val as proxy)
                for lag in [1, 2, 4]:
                    if f"lag{lag}_{ch_lower}" in base_features:
                        base_features[f"lag{lag}_{ch_lower}"] = spend
                for roll in [4, 8]:
                    if f"roll{roll}w_{ch_lower}" in base_features:
                        base_features[f"roll{roll}w_{ch_lower}"] = spend

            # total_digital_spend
            if "total_digital_spend" in base_features:
                base_features["total_digital_spend"] = sum(
                    max(0.0, sim_spends.get(ch, avg_spends[ch])) for ch in DIGITAL_CHANNELS
                )

            # Build feature vector in correct order
            x_vec = np.array([base_features.get(fn, 0.0) for fn in feature_names]).reshape(1, -1)

            if scaler is not None:
                x_vec_scaled = scaler.transform(x_vec)
            else:
                x_vec_scaled = x_vec

            pred_y = float(model.predict(x_vec_scaled)[0])

            # Baseline prediction (avg spends)
            base_vec_dict = dict(base_features)
            for ch in CHANNELS:
                ch_lower = ch.lower()
                spend_b = avg_spends[ch]
                decay = adstock_decay.get(ch, 0.4)
                adstock_b = spend_b * (1 + decay)
                if f"adstock_{ch_lower}" in base_vec_dict:
                    base_vec_dict[f"adstock_{ch_lower}"] = adstock_b
                if adstock_b > 0:
                    hill_b = (adstock_b ** hill_alpha) / (adstock_b ** hill_alpha + hill_gamma ** hill_alpha)
                else:
                    hill_b = 0.0
                if f"sat_hill_{ch_lower}" in base_vec_dict:
                    base_vec_dict[f"sat_hill_{ch_lower}"] = hill_b
                for lag in [1, 2, 4]:
                    if f"lag{lag}_{ch_lower}" in base_vec_dict:
                        base_vec_dict[f"lag{lag}_{ch_lower}"] = spend_b
                for roll in [4, 8]:
                    if f"roll{roll}w_{ch_lower}" in base_vec_dict:
                        base_vec_dict[f"roll{roll}w_{ch_lower}"] = spend_b
            if "total_digital_spend" in base_vec_dict:
                base_vec_dict["total_digital_spend"] = sum(avg_spends[ch] for ch in DIGITAL_CHANNELS)

            x_base = np.array([base_vec_dict.get(fn, 0.0) for fn in feature_names]).reshape(1, -1)
            if scaler is not None:
                x_base_scaled = scaler.transform(x_base)
            else:
                x_base_scaled = x_base
            baseline_pred = float(model.predict(x_base_scaled)[0])

            delta_pred = pred_y - baseline_pred
            eval_report = load_eval_report()
            res_std_sim = eval_report["diagnostics"]["residual_std"] if eval_report else 0.25

            st.metric(
                label="Predicted y",
                value=f"{pred_y:.3f}",
                delta=f"{delta_pred:+.3f} vs baseline",
            )
            st.caption(f"Predicted y range: [{pred_y - 1.96*res_std_sim:.3f}, {pred_y + 1.96*res_std_sim:.3f}] (95% CI)")

        except Exception as e:
            st.error(f"Prediction error: {e}")
            pred_y = float(df["y"].mean())
            baseline_pred = pred_y
            delta_pred = 0.0

        # Allocation donut (live-updating)
        sim_spend_vals = [sim_spends.get(ch, avg_spends[ch]) for ch in CHANNELS]
        sim_spend_total = sum(sim_spend_vals)
        fig_sim_donut = go.Figure(go.Pie(
            labels=CHANNELS,
            values=sim_spend_vals,
            hole=0.5,
            marker=dict(colors=[CHANNEL_COLORS[ch] for ch in CHANNELS]),
            textinfo="label+percent",
        ))
        fig_sim_donut.update_layout(
            title="Current Scenario Allocation",
            height=320,
            showlegend=False,
            annotations=[dict(text="Spend<br>Allocation", x=0.5, y=0.5, font_size=12, showarrow=False)],
        )
        st.plotly_chart(fig_sim_donut, use_container_width=True)

    # ---- ROW 3: Active channel response curve ----
    st.subheader("Response Curve — Active Channel")
    last_ch = st.session_state.get("sim_last_channel", "Facebook")
    current_spend_val = sim_spends.get(last_ch, avg_spends[last_ch])

    if last_ch in df.columns:
        ch_vals = df[last_ch].values
        y_vals_rc = df["y"].values
        ch_pos = ch_vals >= 0

        fig_curve = go.Figure()
        fig_curve.add_trace(go.Scatter(
            x=ch_vals[ch_pos], y=y_vals_rc[ch_pos],
            mode="markers",
            marker=dict(color=CHANNEL_COLORS[last_ch], size=5, opacity=0.5),
            name="Historical data",
        ))
        try:
            coeffs_rc = np.polyfit(ch_vals[ch_pos], y_vals_rc[ch_pos], 1)
            x_rc = np.linspace(0, ch_vals.max(), 100)
            y_rc = np.polyval(coeffs_rc, x_rc)
            fig_curve.add_trace(go.Scatter(
                x=x_rc, y=y_rc,
                mode="lines",
                line=dict(color=CHANNEL_COLORS[last_ch], width=2.5),
                name="Response curve",
            ))
        except Exception:
            pass

        # Mark current spend position
        fig_curve.add_vline(
            x=current_spend_val,
            line_color=SEMANTIC["negative_lift"],
            line_width=2.5,
            line_dash="dash",
            annotation_text=f"Current: {current_spend_val:.2f}",
            annotation_position="top",
        )
        fig_curve.update_layout(
            title=f"Response Curve — {last_ch} (r={CHANNEL_CORRELATIONS.get(last_ch, 0):.2f} with y)",
            height=320,
            xaxis_title=f"{last_ch} Spend Index",
            yaxis_title="y",
        )
        st.plotly_chart(fig_curve, use_container_width=True)

    # ---- ROW 4: Scenario comparison ----
    if st.session_state["saved_scenarios"]:
        show_compare = st.button("Compare Scenarios")
        if show_compare:
            scenario_rows = []
            for sc in st.session_state["saved_scenarios"]:
                row = {"Scenario": sc["name"]}
                row.update({ch: round(sc["spends"].get(ch, avg_spends[ch]), 3) for ch in CHANNELS})
                scenario_rows.append(row)

            sc_df = pd.DataFrame(scenario_rows)

            # Styling: compare each channel to baseline avg
            def color_cells(val, baseline, col_name):
                if col_name == "Scenario":
                    return ""
                try:
                    fval = float(val)
                    bval = float(baseline.get(col_name, fval))
                    if fval > bval * 1.01:
                        return "background-color: #d4edda"
                    elif fval < bval * 0.99:
                        return "background-color: #f8d7da"
                    return ""
                except Exception:
                    return ""

            st.subheader("Saved Scenarios")
            st.dataframe(sc_df, use_container_width=True, hide_index=True)

            if st.button("Clear All Scenarios"):
                st.session_state["saved_scenarios"] = []
                st.rerun()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    df = load_raw_data()
    init_session_state(df)

    filtered_df, selected_channels, granularity, show_holidays = render_sidebar(df)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Overview",
        "Media Analysis",
        "Model Results",
        "Budget Simulator",
    ])

    with tab1:
        render_overview(df, filtered_df, selected_channels, granularity, show_holidays)

    with tab2:
        render_media_analysis(df, filtered_df, selected_channels, granularity)

    with tab3:
        render_model_results(df)

    with tab4:
        render_budget_simulator(df)


if __name__ == "__main__":
    main()
